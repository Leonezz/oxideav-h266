//! r434 — whole-bitstream decode driver.
//!
//! Everything below the picture level (CTU walk, reconstruction,
//! in-loop filters) has lived in [`crate::ctu`] for many rounds; what
//! was missing was the stream-level glue an Annex-B *elementary
//! stream* needs: parameter-set pools, access-unit assembly, §8.3.1
//! picture-order-count derivation, §8.3.2 reference-picture-list
//! resolution against a decoded-picture buffer, §8.3.3-style DPB
//! retention, CLVSS / RASL handling across concatenated CVSs, and the
//! per-slice walker wiring (ALF / LMCS / scaling-list APS bindings,
//! temporal-MVP collocated selection, the PH inter-tool switches).
//!
//! [`StreamDecoder::decode_annex_b`] drives a caller-supplied sink
//! with every decoded picture in decode order; each carries its CVS
//! index, `PicOrderCntVal`, output flag and conformance-crop window,
//! so output-order sequencing (ascending POC within a CVS for these
//! single-AU-per-picture streams) is a caller-side sort.
//!
//! Remaining fail-fast gates surface as `Error::Unsupported` with a
//! precise reason (so a conformance triage can classify streams) from
//! the tool that lacks them.
//! Reconstruction runs on BitDepth-parametric `u16` planes (8..=16).

use std::collections::HashMap;
use std::sync::Arc;

use oxideav_core::{ColorSignal, Error, Result, TransferCharacteristics};

use crate::aps::{AdaptationParameterSet, ApsParamsType, parse_aps};
use crate::ctu::{CtuLayout, CtuWalker};
use crate::inter::{ExplicitWpTables, MotionField, ReferencePicture};
use crate::nal::{NalHeader, NalUnitType, extract_rbsp, iter_annex_b};
use crate::picture_hash::PictureHashStatus;
use crate::picture_header::{PictureHeader, parse_picture_header, parse_picture_header_stateful};
use crate::pps::{PicParameterSet, parse_pps};
use crate::reconstruct::PictureBuffer;
use crate::ref_pic_list::{
    BuiltRefPicEntry, HeaderRefPicList, RefPicKind, RefPicListInputs, build_ref_pic_list,
};
use crate::sei_payload::{
    ContentLightLevelInfo, MasteringDisplayColourVolume, SeiPayload, parse_sei_payload,
};
use crate::slice_header::{
    PhAlfState, PhState, SliceType, StatefulSliceHeader, parse_slice_header_stateful_with_scan,
};
use crate::sps::{SeqParameterSet, parse_sps};
use crate::tile_scan::TileScan;
use crate::vui::VuiParameters;

/// One decoded picture, in decode order.
#[non_exhaustive]
pub struct DecodedPicture {
    /// 0-based index of the CVS this picture belongs to (increments at
    /// every CLVSS picture — IDR, or CRA/GDR starting the sequence).
    pub cvs_idx: u32,
    /// `PicOrderCntVal` (§8.3.1).
    pub poc: i32,
    /// `ph_pic_output_flag` — `false` pictures are decoded for
    /// reference only and never presented.
    pub output_flag: bool,
    /// Full (uncropped) reconstruction. Chroma planes are meaningful
    /// only for `chroma_format_idc != 0`, at the format's
    /// `SubWidthC` / `SubHeightC` geometry.
    pub frame: PictureBuffer,
    /// Conformance-crop window in luma samples: `(left, top, width,
    /// height)`.
    pub crop: (usize, usize, usize, usize),
    /// `sps_chroma_format_idc`.
    pub chroma_format_idc: u8,
    /// Luma/chroma bit depth (from the SPS).
    pub bit_depth: u32,
    /// r487 — the stream-level facts in force for this picture: the
    /// output-order bounds and timing of its SPS, the VUI colour
    /// description, and the CLVS-persistent SEI state (mastering
    /// display, content light level, preferred transfer
    /// characteristics) as of this picture.
    pub output_info: OutputInfo,
    /// r487 — the SEI messages of this picture's access unit, typed:
    /// the prefix SEI NAL units that preceded its first slice, then
    /// its suffix SEI NAL units (at most [`MAX_SEI_MESSAGES_PER_PICTURE`]).
    pub sei: Vec<SeiPayload>,
    /// r487 — the result of checking the reconstruction against the
    /// picture's decoded picture hash SEI message. `None` when the
    /// check is off ([`StreamDecoder::set_verify_picture_hash`]), the
    /// picture carried no such message, or the message is one a
    /// decoder ignores (reserved hash type).
    pub hash_status: Option<PictureHashStatus>,
}

/// Most SEI messages kept per picture (prefix and suffix together); a
/// hostile access unit cannot grow the per-picture list past this.
pub const MAX_SEI_MESSAGES_PER_PICTURE: usize = 64;

/// A reference picture retained in the decoded-picture buffer.
struct DpbEntry {
    poc: i32,
    frame: std::sync::Arc<PictureBuffer>,
    motion: Option<std::sync::Arc<MotionField>>,
    /// r490 — the picture size and scaling window the picture was
    /// coded with ([`ref_geometry`]).
    geometry: [i64; 6],
}

/// §7.4.3.5 — the facts §8.3.2 derives `RefPicScale` /
/// `RefPicIsScaled` from and §8.5.6.3.1 positions a reference fetch
/// with: the picture size and the scaling window offsets (the
/// conformance window offsets when
/// `pps_scaling_window_explicit_signalling_flag` is 0). Two pictures
/// with equal values reference each other sample for sample.
fn ref_geometry(pps: &PicParameterSet) -> [i64; 6] {
    let win = match (pps.scaling_window, pps.conformance_window) {
        (Some(w), _) => [
            i64::from(w.left_offset),
            i64::from(w.right_offset),
            i64::from(w.top_offset),
            i64::from(w.bottom_offset),
        ],
        (None, Some(c)) => [
            i64::from(c.left_offset),
            i64::from(c.right_offset),
            i64::from(c.top_offset),
            i64::from(c.bottom_offset),
        ],
        (None, None) => [0; 4],
    };
    [
        i64::from(pps.pps_pic_width_in_luma_samples),
        i64::from(pps.pps_pic_height_in_luma_samples),
        win[0],
        win[1],
        win[2],
        win[3],
    ]
}

/// §7.4.3.6. Slots are shared by prefix and suffix NALs but separate
/// for ALF (8), LMCS (4) and scaling lists (8). Keep the intact RBSP
/// only while checking repetitions in the current picture unit.
struct ApsSlot {
    header: NalHeader,
    set: AdaptationParameterSet,
}

impl ApsSlot {
    fn same_slot(&self, other: &Self) -> bool {
        self.set.aps_params_type == other.set.aps_params_type
            && self.set.aps_adaptation_parameter_set_id == other.set.aps_adaptation_parameter_set_id
    }

    fn prefix(&self) -> bool {
        self.header.nal_unit_type == NalUnitType::PrefixApsNut
    }
}

/// Implementation limit on retained RBSPs for duplicate detection.
/// Active slots retain only the parsed parameter data.
const MAX_PENDING_APS_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct ApsPool {
    active: Vec<ApsSlot>,
    pending: Vec<ApsSlot>,
}

impl ApsPool {
    fn stage(&mut self, header: NalHeader, rbsp: &[u8]) -> Result<()> {
        if rbsp.len() > MAX_PENDING_APS_BYTES {
            return Err(Error::resource_exhausted(
                "h266 stream: APS byte budget exceeded",
            ));
        }
        let set = parse_aps(rbsp)?;
        if matches!(set.aps_params_type, ApsParamsType::Reserved(_)) {
            return Ok(());
        }
        let next = ApsSlot { header, set };
        if let Some(prev) = self
            .pending
            .iter()
            .find(|p| p.prefix() == next.prefix() && p.same_slot(&next))
        {
            if prev.set.payload != next.set.payload
                || prev.header.nuh_layer_id != header.nuh_layer_id
                || prev.header.temporal_id() != header.temporal_id()
            {
                return Err(Error::invalid(
                    "h266 stream: conflicting APSs in picture unit",
                ));
            }
        } else {
            let held: usize = self.pending.iter().map(|p| p.set.payload.len()).sum();
            if held > MAX_PENDING_APS_BYTES - rbsp.len() {
                return Err(Error::resource_exhausted(
                    "h266 stream: APS byte budget exceeded",
                ));
            }
            self.pending.push(next);
        }
        Ok(())
    }

    /// A new prefix shadows the old slot even if its TemporalId
    /// disallows use. No suffix of this picture is visible yet.
    fn visible(&self, layer: u8, tid: u8) -> impl Iterator<Item = &AdaptationParameterSet> + Clone {
        let prefix = self.pending.iter().filter(|p| p.prefix());
        let retained = self
            .active
            .iter()
            .filter(move |old| !self.pending.iter().any(|p| p.prefix() && p.same_slot(old)));
        prefix
            .chain(retained)
            .filter(move |p| p.header.nuh_layer_id == layer && p.header.temporal_id() <= tid)
            .map(|p| &p.set)
    }

    fn commit(&mut self) {
        for mut update in self.pending.drain(..) {
            update.set.payload = Vec::new();
            if let Some(slot) = self.active.iter_mut().find(|s| s.same_slot(&update)) {
                *slot = update;
            } else {
                self.active.push(update);
            }
        }
    }
}

/// One picture's NAL bundle while its slices are being collected.
struct PictureUnit {
    nal_type: NalUnitType,
    layer_id: u8,
    temporal_id: u8,
    ph: PictureHeader,
    /// Parsed slice headers in decode order.
    slices: Vec<StatefulSliceHeader>,
    /// SEI messages of the picture (prefix, then suffix).
    sei: Vec<SeiPayload>,
}

/// Annex-B VVC elementary-stream decoder (stream-level glue over the
/// CTU walker).
#[derive(Default)]
pub struct StreamDecoder {
    spss: HashMap<u8, SeqParameterSet>,
    ppss: HashMap<u8, PicParameterSet>,
    /// §6.5.1 picture layout (tile grid, CTB lists of the slices,
    /// slice ↔ subpicture tables) per PPS id — derived when the first
    /// slice header or picture needs it and kept until that PPS or any
    /// SPS is replaced, so a slice header costs its own syntax only. A
    /// pair that fails the §7.4.3.5 cross-checks or the derivation
    /// keeps its error: every further slice referring to it is refused
    /// without repeating the work.
    layouts: HashMap<u8, Result<Arc<TileScan>>>,
    /// RBSP bytes of the SPS / PPS held per id: a parameter set sent
    /// again unchanged (as streams do at every random access point)
    /// leaves the derived layouts in place.
    sps_bytes: HashMap<u8, Vec<u8>>,
    pps_bytes: HashMap<u8, Vec<u8>>,
    aps: ApsPool,
    dpb: Vec<DpbEntry>,
    /// (PicOrderCntLsb, PicOrderCntMsb) of `prevTid0Pic` (§8.3.1).
    prev_tid0: Option<(u32, i32)>,
    /// True when the next IRAP/GDR picture starts a new CLVS (stream
    /// start / after end-of-sequence).
    clvss_pending: bool,
    /// True while RASL pictures associated with the last IRAP must be
    /// discarded (the IRAP was a CLVSS CRA — its leading pictures
    /// reference pictures from before the random-access point).
    discard_rasl: bool,
    cvs_idx: u32,
    started: bool,
    /// r477 — the picture header NAL waiting for its first slice
    /// (separate-PH streams), held across [`Self::push_nal`] calls.
    pending_ph: Option<PictureHeader>,
    /// r477 — the picture whose slices are being collected, held
    /// across [`Self::push_nal`] calls until the next picture starts
    /// or [`Self::finish_picture`] runs.
    cur: Option<PictureUnit>,
    /// r477 — `width × height` ceiling (luma samples) checked against
    /// every SPS / PPS before the parameter set is accepted, so a
    /// hostile header never reaches an allocation.
    max_pixels: Option<u64>,
    /// r477 — output-process parameters of the SPS the most recently
    /// decoded picture referenced (DPB sizing + timing), for the
    /// framework decoder's output-order bumping.
    last_output_info: Option<OutputInfo>,
    /// r487 — prefix SEI messages waiting for the picture they
    /// precede.
    pending_sei: Vec<SeiPayload>,
    /// r487 — SEI state that persists to the end of the CLVS.
    clvs_sei: ClvsSeiState,
    /// r487 — check each picture against its decoded picture hash SEI
    /// message.
    verify_picture_hash: bool,
    /// r487 — worker threads the per-picture parallel stages may use
    /// (0 and 1 both mean serial).
    threads: usize,
}

/// The SEI messages whose content persists from the picture that
/// carries them to the end of the CLVS (Rec. ITU-T H.274 §8.9.2,
/// §8.10.2, §8.12.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClvsSeiState {
    mastering_display: Option<MasteringDisplayColourVolume>,
    content_light_level: Option<ContentLightLevelInfo>,
    preferred_transfer_characteristics: Option<u8>,
}

/// r477 — the SPS-level facts a presentation layer needs per decoded
/// picture: the §C.5.2 output-order bumping bounds and the
/// §7.4.6.1 timing pair. Read through
/// [`StreamDecoder::last_output_info`] after a picture reaches the
/// sink.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputInfo {
    /// `dpb_max_num_reorder_pics[ Htid ]` — the maximum number of
    /// pictures that may precede any picture in decoding order and
    /// follow it in output order (0 when the SPS carries no
    /// `dpb_parameters()` — single-layer streams always do).
    pub max_num_reorder_pics: u32,
    /// `dpb_max_latency_increase_plus1[ Htid ]` (0 = no latency
    /// limit); `MaxLatencyPictures = max_num_reorder_pics +
    /// max_latency_increase_plus1 − 1`.
    pub max_latency_increase_plus1: u32,
    /// `dpb_max_dec_pic_buffering_minus1[ Htid ] + 1`.
    pub max_dec_pic_buffering: u32,
    /// `num_units_in_tick` / `time_scale` of the SPS
    /// `general_timing_hrd_parameters()` when signalled.
    pub num_units_in_tick: Option<u32>,
    /// See [`Self::num_units_in_tick`].
    pub time_scale: Option<u32>,
    /// `sps_max_sublayers_minus1 + 1`.
    pub num_sublayers: u32,
    /// r487 — the SPS `vui_parameters()` (Rec. ITU-T H.274 §7), when
    /// the SPS carries one.
    pub vui: Option<VuiParameters>,
    /// r487 — `sps_field_seq_flag`: the pictures of the CLVS are
    /// fields.
    pub field_seq_flag: bool,
    /// r487 — the mastering display colour volume SEI message in
    /// force for the CLVS.
    pub mastering_display: Option<MasteringDisplayColourVolume>,
    /// r487 — the content light level information SEI message in
    /// force for the CLVS.
    pub content_light_level: Option<ContentLightLevelInfo>,
    /// r487 — `preferred_transfer_characteristics` of the alternative
    /// transfer characteristics SEI message in force for the CLVS.
    pub preferred_transfer_characteristics: Option<u8>,
}

impl OutputInfo {
    fn from_sps(sps: &SeqParameterSet) -> Self {
        let last = sps
            .dpb_parameters
            .as_ref()
            .and_then(|d| d.sublayers.last().copied());
        Self {
            max_num_reorder_pics: last.map(|l| l.max_num_reorder_pics).unwrap_or(0),
            max_latency_increase_plus1: last.map(|l| l.max_latency_increase_plus1).unwrap_or(0),
            max_dec_pic_buffering: last
                .map(|l| l.max_dec_pic_buffering_minus1 + 1)
                .unwrap_or(1),
            num_units_in_tick: sps.general_timing_hrd.as_ref().map(|t| t.num_units_in_tick),
            time_scale: sps.general_timing_hrd.as_ref().map(|t| t.time_scale),
            num_sublayers: u32::from(sps.sps_max_sublayers_minus1) + 1,
            vui: sps.vui,
            field_seq_flag: sps.sps_field_seq_flag,
            mastering_display: None,
            content_light_level: None,
            preferred_transfer_characteristics: None,
        }
    }

    /// The colour description of the output as a core
    /// [`ColorSignal`]: the VUI colour description, with the transfer
    /// characteristics replaced by the alternative transfer
    /// characteristics SEI message's preferred value when one is in
    /// force (H.274 §8.12.2 — the value a decoder that understands the
    /// message should interpret the pictures with). Unspecified
    /// without a VUI colour description and without that message.
    pub fn color_signal(&self) -> ColorSignal {
        let mut signal = self
            .vui
            .map(|v| v.color_signal())
            .unwrap_or_else(ColorSignal::unspecified);
        if let Some(t) = self.preferred_transfer_characteristics {
            signal = signal.with_transfer(TransferCharacteristics(t));
        }
        signal
    }
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self {
            clvss_pending: true,
            ..Default::default()
        }
    }

    /// r477 — cap the picture area (`pps_pic_width_in_luma_samples ×
    /// pps_pic_height_in_luma_samples`, and the SPS maxima) accepted
    /// from parameter sets. A parameter set above the cap is refused
    /// with [`Error::ResourceExhausted`] before any plane is
    /// allocated. `None` (the default) keeps the level-independent
    /// 16384 × 16384 parser bound only.
    pub fn set_max_pixels(&mut self, max_pixels: Option<u64>) {
        self.max_pixels = max_pixels;
    }

    /// r477 — the output-process parameters of the SPS referenced by
    /// the most recently decoded picture (`None` before the first
    /// picture).
    pub fn last_output_info(&self) -> Option<OutputInfo> {
        self.last_output_info
    }

    /// r487 — check every decoded picture against its decoded picture
    /// hash SEI message (Rec. ITU-T H.274 §8.8: MD5, CRC or checksum
    /// per colour component) and report the outcome in
    /// [`DecodedPicture::hash_status`]. Off by default — hashing a
    /// picture costs a pass over its samples. A mismatch is reported,
    /// not turned into an error: the picture is still handed out.
    pub fn set_verify_picture_hash(&mut self, on: bool) {
        self.verify_picture_hash = on;
    }

    /// r490 — the motion field stored with the most recently decoded
    /// picture (what a later picture's §8.5.2.11 collocated derivation
    /// reads); `None` before the first picture.
    #[doc(hidden)]
    pub fn newest_picture_motion(&self) -> Option<std::sync::Arc<MotionField>> {
        self.dpb.last().and_then(|d| d.motion.clone())
    }

    /// r487 — let the stages of a picture that are independent per
    /// CTB row (today: the adaptive loop filter, the largest single
    /// stage of a decode) run on up to `threads` threads. The default
    /// is serial. Decoded pictures are identical for every value.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// Parse the messages of one SEI NAL unit. A malformed SEI NAL
    /// unit or message body is dropped — SEI never stops the decode
    /// (§D.1: not required for constructing the samples).
    fn collect_sei(&self, rbsp: &[u8], suffix: bool, into: &mut Vec<SeiPayload>) {
        let Ok(sei) = crate::sei_rbsp::parse_sei_rbsp(rbsp) else {
            return;
        };
        for m in &sei.messages {
            if into.len() >= MAX_SEI_MESSAGES_PER_PICTURE {
                break;
            }
            if let Ok(p) = parse_sei_payload(m.payload_type, m.payload, suffix) {
                into.push(p);
            }
        }
    }

    /// r477 — a parameter set already in the pools, by id.
    pub fn sps(&self, id: u8) -> Option<&SeqParameterSet> {
        self.spss.get(&id)
    }

    /// r477 — the SPS a presentation layer should describe the stream
    /// with before the first picture decodes: the one the most recent
    /// PPS references, else the lowest-id SPS in the pool.
    pub fn any_sps(&self) -> Option<&SeqParameterSet> {
        let mut ids: Vec<u8> = self.spss.keys().copied().collect();
        ids.sort_unstable();
        ids.first().and_then(|id| self.spss.get(id))
    }

    /// r477 — mark the end of the current coded video sequence: the
    /// next IRAP / GDR picture starts a new CLVS (what an EOS / EOB
    /// NAL unit does in-band). The in-flight picture is finished first
    /// through `sink`.
    pub fn end_of_sequence(&mut self, sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        self.finish_picture(sink)?;
        self.clvss_pending = true;
        Ok(())
    }

    /// r477 — forget every decoded picture and the in-flight state
    /// (a container seek): the DPB, the POC anchor, the pending
    /// picture header and the picture being collected. Parameter sets
    /// stay in their pools (the ones a configuration record supplied
    /// must survive the seek); the next IRAP / GDR picture starts a
    /// new CLVS.
    pub fn reset_pictures(&mut self) {
        self.dpb.clear();
        self.prev_tid0 = None;
        if self.cur.is_none() && self.pending_ph.is_none() {
            self.aps.commit();
        }
        self.discard_pending_picture();
        self.clvss_pending = true;
        self.discard_rasl = false;
        self.started = false;
    }

    fn check_area(&self, what: &str, w: u64, h: u64) -> Result<()> {
        if let Some(cap) = self.max_pixels {
            let area = w.saturating_mul(h);
            if area > cap {
                return Err(Error::resource_exhausted(format!(
                    "h266 stream: {what} {w}x{h} ({area} luma samples) exceeds the {cap}-sample \
                     decoder limit"
                )));
            }
        }
        Ok(())
    }

    /// Decode a whole Annex-B elementary stream, feeding every decoded
    /// picture (in decode order) to `sink`.
    pub fn decode_annex_b(
        &mut self,
        bs: &[u8],
        sink: &mut dyn FnMut(DecodedPicture),
    ) -> Result<()> {
        for nal in iter_annex_b(bs) {
            self.push_nal(nal.raw, sink)?;
        }
        self.finish_picture(sink)
    }

    /// r477 — finish the picture whose slices are being collected (if
    /// any): decode it and hand it to `sink`. Call at the end of an
    /// access unit / packet, before a flush, and whenever the caller
    /// knows no further slice of the current picture will arrive.
    pub fn finish_picture(&mut self, sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        if let Some(pic) = self.cur.take()
            && let Err(error) = self.decode_picture(pic, sink)
        {
            self.discard_pending_picture();
            return Err(error);
        }
        // The explicit end of a header-only configuration record
        // also activates its parameter sets (including across a seek).
        if self.pending_ph.is_none() {
            self.aps.commit();
        }
        Ok(())
    }

    /// Delimit a picture only after its first VCL NAL. Consecutive
    /// prefixes, including those following a PH, belong to one PU.
    fn finish_current(&mut self, sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        if self.cur.is_some() {
            self.finish_picture(sink)?;
        }
        Ok(())
    }

    fn discard_pending_picture(&mut self) {
        self.pending_ph = None;
        self.cur = None;
        self.pending_sei.clear();
        self.aps.pending.clear();
    }

    /// r477 — push one NAL unit (`raw` = the 2-byte NAL header plus the
    /// still emulation-prevented payload, no start code / length
    /// prefix). Parameter sets go to the pools, a picture header /
    /// first slice opens a picture (decoding the previous one through
    /// `sink`), further slices join it, EOS / EOB end the CVS. The
    /// picture a packet ends with is NOT decoded here —
    /// [`Self::finish_picture`] does that — so a picture may span
    /// several pushes. On error the incomplete picture and its staged
    /// APS updates are discarded. Earlier completed pictures stay valid.
    pub fn push_nal(&mut self, raw: &[u8], sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        let result = self.collect_nal(raw, sink);
        if result.is_err() {
            self.discard_pending_picture();
        }
        result
    }

    fn collect_nal(&mut self, raw: &[u8], sink: &mut dyn FnMut(DecodedPicture)) -> Result<()> {
        let header = NalHeader::parse(raw)?;
        let payload = &raw[2..];
        let t = header.nal_unit_type;
        // §7.4.2.4.4: one standalone PH at most, after SPS and PPS.
        if self.pending_ph.is_some()
            && matches!(
                t,
                NalUnitType::SpsNut | NalUnitType::PpsNut | NalUnitType::PhNut
            )
        {
            return Err(Error::invalid(
                "h266 stream: parameter set or duplicate PH after PH",
            ));
        }
        match t {
            NalUnitType::SpsNut | NalUnitType::PpsNut | NalUnitType::PrefixApsNut => {
                // A prefix non-VCL NAL opens a new access unit —
                // finish the picture in flight before the pools
                // change under it.
                self.finish_current(sink)?;
                let rbsp = extract_rbsp(payload);
                match t {
                    NalUnitType::SpsNut => {
                        let sps = parse_sps(&rbsp)?;
                        self.check_area(
                            "SPS maximum picture size",
                            u64::from(sps.sps_pic_width_max_in_luma_samples),
                            u64::from(sps.sps_pic_height_max_in_luma_samples),
                        )?;
                        let id = sps.sps_seq_parameter_set_id;
                        if self.sps_bytes.get(&id) != Some(&rbsp) {
                            self.layouts.clear();
                            self.sps_bytes.insert(id, rbsp);
                        }
                        self.spss.insert(id, sps);
                    }
                    NalUnitType::PpsNut => {
                        let pps = parse_pps(&rbsp)?;
                        self.check_area(
                            "PPS picture size",
                            u64::from(pps.pps_pic_width_in_luma_samples),
                            u64::from(pps.pps_pic_height_in_luma_samples),
                        )?;
                        let id = pps.pps_pic_parameter_set_id;
                        if self.pps_bytes.get(&id) != Some(&rbsp) {
                            self.layouts.remove(&id);
                            self.pps_bytes.insert(id, rbsp);
                        }
                        self.ppss.insert(id, pps);
                    }
                    _ => self.aps.stage(header, &rbsp)?,
                }
            }
            NalUnitType::SuffixApsNut => {
                // §7.4.2.4.4. Keep accepting this PU's suffix SEIs,
                // including decoded picture hashes, after its suffix APS.
                if self.cur.is_none() {
                    return Err(Error::invalid("h266 stream: suffix APS before any slice"));
                }
                self.aps.stage(header, &extract_rbsp(payload))?;
            }
            NalUnitType::PhNut => {
                self.finish_current(sink)?;
                let rbsp = extract_rbsp(payload);
                let lead = parse_picture_header(&rbsp)?;
                let (sps, pps) = self.resolve_ps(lead.ph_pic_parameter_set_id)?;
                self.pending_ph = Some(parse_picture_header_stateful(&rbsp, sps, pps)?);
            }
            NalUnitType::EosNut | NalUnitType::EobNut => {
                self.finish_current(sink)?;
                self.clvss_pending = true;
            }
            _ if t.is_vcl() => {
                let rbsp = extract_rbsp(payload);
                let temporal_id = header.temporal_id();
                // Peek the first bit: PH-in-SH starts a new picture.
                let ph_in_sh = rbsp.first().map(|b| b & 0x80 != 0).unwrap_or(false);
                if ph_in_sh {
                    if self.pending_ph.is_some() {
                        return Err(Error::invalid(
                            "h266 stream: embedded PH after standalone PH",
                        ));
                    }
                    self.finish_current(sink)?;
                    let lead = crate::slice_header::parse_slice_header(&rbsp)?;
                    let pps_id = lead
                        .embedded_picture_header
                        .as_ref()
                        .map(|l| l.ph_pic_parameter_set_id)
                        .ok_or_else(|| Error::invalid("h266 stream: PH-in-SH without PH"))?;
                    let scan = self.layout(pps_id)?;
                    let (sps, pps) = self.resolve_ps(pps_id)?;
                    let ph_state = PhState {
                        nal_unit_type: t,
                        num_extra_sh_bits: sps.num_extra_sh_bits,
                        ..Default::default()
                    };
                    let sh =
                        parse_slice_header_stateful_with_scan(&rbsp, sps, pps, &ph_state, &scan)?;
                    let ph = sh
                        .embedded_ph
                        .as_deref()
                        .cloned()
                        .ok_or_else(|| Error::invalid("h266 stream: embedded PH missing"))?;
                    self.cur = Some(PictureUnit {
                        nal_type: t,
                        layer_id: header.nuh_layer_id,
                        temporal_id,
                        ph,
                        slices: vec![sh],
                        sei: std::mem::take(&mut self.pending_sei),
                    });
                } else if let Some(ph) = self.pending_ph.take() {
                    // Separate PH: the pending PhNut opens a new picture.
                    self.finish_current(sink)?;
                    let sh = self.parse_slice_with_ph(&rbsp, &ph, t)?;
                    self.cur = Some(PictureUnit {
                        nal_type: t,
                        layer_id: header.nuh_layer_id,
                        temporal_id,
                        ph,
                        slices: vec![sh],
                        sei: std::mem::take(&mut self.pending_sei),
                    });
                } else {
                    // …or this slice continues the current picture.
                    let current = self.cur.as_ref().ok_or_else(|| {
                        Error::invalid("h266 stream: VCL NAL before any picture header")
                    })?;
                    if self.aps.pending.iter().any(|p| !p.prefix()) {
                        return Err(Error::invalid("h266 stream: slice after suffix APS"));
                    }
                    if current.layer_id != header.nuh_layer_id || current.temporal_id != temporal_id
                    {
                        return Err(Error::invalid(
                            "h266 stream: slice layer or temporal ID changed",
                        ));
                    }
                    let ph = current.ph.clone();
                    let sh = self.parse_slice_with_ph(&rbsp, &ph, t)?;
                    if let Some(pic) = self.cur.as_mut() {
                        pic.slices.push(sh);
                    }
                }
            }
            NalUnitType::PrefixSeiNut => {
                // A prefix SEI NAL unit precedes the first VCL NAL
                // unit of its picture unit: the picture in flight is
                // complete.
                self.finish_current(sink)?;
                let rbsp = extract_rbsp(payload);
                let mut pending = std::mem::take(&mut self.pending_sei);
                self.collect_sei(&rbsp, false, &mut pending);
                self.pending_sei = pending;
            }
            NalUnitType::SuffixSeiNut => {
                // A suffix SEI NAL unit follows the last VCL NAL unit
                // of the picture it belongs to.
                if let Some(mut pic) = self.cur.take() {
                    let rbsp = extract_rbsp(payload);
                    self.collect_sei(&rbsp, true, &mut pic.sei);
                    self.cur = Some(pic);
                }
            }
            _ => {} // AUD / filler / reserved — no decode state.
        }
        Ok(())
    }

    fn resolve_ps(&self, pps_id: u32) -> Result<(&SeqParameterSet, &PicParameterSet)> {
        let pps = self
            .ppss
            .get(&(pps_id as u8))
            .ok_or_else(|| Error::invalid(format!("h266 stream: unknown PPS id {pps_id}")))?;
        let sps = self
            .spss
            .get(&pps.pps_seq_parameter_set_id)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "h266 stream: unknown SPS id {}",
                    pps.pps_seq_parameter_set_id
                ))
            })?;
        Ok((sps, pps))
    }

    /// The §6.5.1 layout of PPS `pps_id` and the SPS it refers to,
    /// from the cache or derived now (after the §7.4.3.5 cross-checks
    /// of the pair, so a PPS that does not fit its SPS never reaches
    /// the derivation).
    fn layout(&mut self, pps_id: u32) -> Result<Arc<TileScan>> {
        let key = pps_id as u8;
        if let Some(cached) = self.layouts.get(&key) {
            return match cached {
                Ok(scan) => Ok(scan.clone()),
                Err(e) => Err(replay_error(e)),
            };
        }
        // An unknown parameter set is not cached: it may still arrive.
        let (sps, pps) = self.resolve_ps(pps_id)?;
        let derived = check_pps_against_sps(sps, pps)
            .and_then(|()| TileScan::derive(sps, pps))
            .map(Arc::new);
        let out = match &derived {
            Ok(scan) => Ok(scan.clone()),
            Err(e) => Err(replay_error(e)),
        };
        self.layouts.insert(key, derived);
        out
    }

    fn parse_slice_with_ph(
        &mut self,
        rbsp: &[u8],
        ph: &PictureHeader,
        nal_type: NalUnitType,
    ) -> Result<StatefulSliceHeader> {
        let scan = self.layout(ph.ph_pic_parameter_set_id)?;
        let (sps, pps) = self.resolve_ps(ph.ph_pic_parameter_set_id)?;
        let ph_state = PhState {
            ph_inter_slice_allowed_flag: ph.ph_inter_slice_allowed_flag,
            ph_intra_slice_allowed_flag: ph.ph_intra_slice_allowed_flag,
            ph_alf_enabled_flag: ph.ph_alf_enabled_flag,
            ph_lmcs_enabled_flag: ph.ph_lmcs_enabled_flag,
            ph_explicit_scaling_list_enabled_flag: ph.ph_explicit_scaling_list_enabled_flag,
            ph_temporal_mvp_enabled_flag: ph.ph_temporal_mvp_enabled_flag,
            ph_sao_luma_enabled_flag: ph.ph_sao_luma_enabled_flag,
            ph_sao_chroma_enabled_flag: ph.ph_sao_chroma_enabled_flag,
            num_extra_sh_bits: sps.num_extra_sh_bits,
            nal_unit_type: nal_type,
            num_ref_entries: [
                ph.ref_pic_lists
                    .as_ref()
                    .map(|r| r[0].rpls.entries.len() as u32)
                    .unwrap_or(0),
                ph.ref_pic_lists
                    .as_ref()
                    .map(|r| r[1].rpls.entries.len() as u32)
                    .unwrap_or(0),
            ],
            ph_collocated_from_l0_flag: ph.ph_collocated_from_l0_flag,
            ph_collocated_ref_idx: ph.ph_collocated_ref_idx,
            ph_alf: PhAlfState::from_ph(ph),
        };
        let sh = parse_slice_header_stateful_with_scan(rbsp, sps, pps, &ph_state, &scan)?;
        // Triage aid (`H266_DBG_SH`): one Debug dump per parsed slice
        // header (the PH state it resolved against first).
        if crate::dbg_env::var_os("H266_DBG_SH").is_some() {
            eprintln!("SH dbg: ph_state={ph_state:?}\nSH dbg: {sh:?}");
        }
        Ok(sh)
    }

    /// §8.3.1 — PicOrderCntVal.
    fn derive_poc(
        &self,
        sps: &SeqParameterSet,
        ph: &PictureHeader,
        is_clvss: bool,
        nal_type: NalUnitType,
        temporal_id: u8,
    ) -> i32 {
        let lsb_bits = sps.sps_log2_max_pic_order_cnt_lsb_minus4 as u32 + 4;
        let max_lsb = 1i32 << lsb_bits;
        let lsb = ph.ph_pic_order_cnt_lsb as i32;
        let msb = if ph.ph_poc_msb_cycle_present_flag {
            ph.ph_poc_msb_cycle_val as i32 * max_lsb
        } else if is_clvss {
            0
        } else if let Some((prev_lsb, prev_msb)) = self.prev_tid0 {
            let prev_lsb = prev_lsb as i32;
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        } else {
            0
        };
        let _ = (nal_type, temporal_id);
        msb + lsb
    }

    /// §8.3.2 — resolve one list against the DPB into walker-ready
    /// reference pictures. `active` truncates to `NumRefIdxActive`.
    fn resolve_list(
        dpb: &[DpbEntry],
        built: &[BuiltRefPicEntry],
        active: usize,
        geometry: [i64; 6],
    ) -> Result<Vec<ReferencePicture>> {
        let mut out = Vec::new();
        for entry in built.iter().take(active) {
            let found = match entry.kind {
                RefPicKind::ShortTerm | RefPicKind::LongTerm => dpb
                    .iter()
                    .find(|d| !entry.is_poc_lsb_only && d.poc == entry.poc),
                RefPicKind::InterLayer => {
                    return Err(Error::unsupported(
                        "h266 stream: inter-layer reference pictures (multilayer) not supported",
                    ));
                }
            };
            let found = found.ok_or_else(|| {
                Error::invalid(format!(
                    "h266 stream: reference POC {} not in DPB (have {:?})",
                    entry.poc,
                    dpb.iter().map(|d| d.poc).collect::<Vec<_>>()
                ))
            })?;
            // §8.3.2 / §8.5.6.3.1 — a reference coded at another size
            // or under another scaling window is fetched through the
            // reference picture resampling arm (scaled positions,
            // Tables 28 – 35), which this decoder does not carry:
            // refuse instead of predicting from unscaled positions.
            if found.geometry != geometry {
                return Err(Error::unsupported(format!(
                    "h266 stream: reference picture resampling (reference POC {} is {}x{}, \
                     the current picture {}x{}, or their scaling windows differ) not supported",
                    found.poc, found.geometry[0], found.geometry[1], geometry[0], geometry[1],
                )));
            }
            out.push(ReferencePicture {
                poc: found.poc,
                frame: found.frame.clone(),
                motion_field: found.motion.clone(),
            });
        }
        Ok(out)
    }

    fn decode_picture(
        &mut self,
        mut pic: PictureUnit,
        sink: &mut dyn FnMut(DecodedPicture),
    ) -> Result<()> {
        // §7.4.8 — when the PPS routes deblocking parameters through a
        // separate PH NAL, absent slice-level parameters inherit the
        // PH-carried values (the SH parser handles the embedded-PH and
        // PPS arms itself).
        if let Some(pps) = self.ppss.get(&(pic.ph.ph_pic_parameter_set_id as u8)) {
            if pps.pps_dbf_info_in_ph_flag && pic.ph.deblocking.present_flag {
                let d = pic.ph.deblocking;
                for sh in &mut pic.slices {
                    if !sh.sh_deblocking_params_present_flag && sh.embedded_ph.is_none() {
                        sh.sh_deblocking_filter_disabled_flag = d.filter_disabled_flag;
                        sh.sh_luma_beta_offset_div2 = d.luma_beta_offset_div2;
                        sh.sh_luma_tc_offset_div2 = d.luma_tc_offset_div2;
                        sh.sh_cb_beta_offset_div2 = d.cb_beta_offset_div2;
                        sh.sh_cb_tc_offset_div2 = d.cb_tc_offset_div2;
                        sh.sh_cr_beta_offset_div2 = d.cr_beta_offset_div2;
                        sh.sh_cr_tc_offset_div2 = d.cr_tc_offset_div2;
                    }
                }
            }
        }
        let sei = std::mem::take(&mut pic.sei);
        let ph = &pic.ph;
        // Triage aid (`H266_DBG_PH`): one Debug dump per picture header.
        if crate::dbg_env::var_os("H266_DBG_PH").is_some() {
            eprintln!(
                "PH full dbg: nal={:?} tid={} {ph:?}",
                pic.nal_type, pic.temporal_id
            );
        }
        let scan = self.layout(ph.ph_pic_parameter_set_id)?;
        let (sps, pps) = self.resolve_ps(ph.ph_pic_parameter_set_id)?;
        let sps = sps.clone();
        let pps = pps.clone();
        check_pps_against_sps(&sps, &pps)?;

        // §7.4.3.4 / §7.4.3.7 eq. 77 — VirtualBoundariesPresentFlag and
        // the VirtualBoundaryPosX / Y arrays (units of 8 luma samples).
        let (vb_cols, vb_rows): (Vec<u32>, Vec<u32>) =
            if sps.tool_flags.virtual_boundaries_enabled_flag {
                if let Some(v) = sps.tool_flags.virtual_boundaries.as_ref() {
                    (
                        v.pos_x_minus1.iter().map(|p| (p + 1) * 8).collect(),
                        v.pos_y_minus1.iter().map(|p| (p + 1) * 8).collect(),
                    )
                } else if let Some(v) = ph.ph_virtual_boundaries.as_ref() {
                    (
                        v.pos_x_minus1.iter().map(|p| (p + 1) * 8).collect(),
                        v.pos_y_minus1.iter().map(|p| (p + 1) * 8).collect(),
                    )
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            };

        let is_irap = matches!(
            pic.nal_type,
            NalUnitType::IdrWRadl | NalUnitType::IdrNLp | NalUnitType::CraNut
        );
        let is_idr = matches!(pic.nal_type, NalUnitType::IdrWRadl | NalUnitType::IdrNLp);
        let is_clvss = (is_irap || pic.nal_type == NalUnitType::GdrNut)
            && (is_idr || self.clvss_pending || !self.started);
        // A failed random-access picture must not evict the preceding
        // DPB or advance the CVS, POC anchor or persistent SEI state.
        let dpb: &[DpbEntry] = if is_clvss { &[] } else { &self.dpb };
        let mut clvs_sei = if is_clvss {
            ClvsSeiState::default()
        } else {
            self.clvs_sei
        };
        let cvs_idx = self.cvs_idx + u32::from(is_clvss);
        let poc = self.derive_poc(&sps, ph, is_clvss, pic.nal_type, pic.temporal_id);
        let max_poc_lsb = 1i32 << (sps.sps_log2_max_pic_order_cnt_lsb_minus4 as u32 + 4);

        // RASL pictures of a CLVSS CRA reference pre-RAP pictures that
        // were never decoded — the spec discards them.
        if pic.nal_type == NalUnitType::RaslNut && self.discard_rasl {
            return Ok(());
        }

        // CLVS-persistent SEI messages carried by this picture.
        for m in &sei {
            match m {
                SeiPayload::MasteringDisplayColourVolume(v) => {
                    clvs_sei.mastering_display = Some(*v);
                }
                SeiPayload::ContentLightLevelInfo(v) => {
                    clvs_sei.content_light_level = Some(*v);
                }
                SeiPayload::AlternativeTransferCharacteristics {
                    preferred_transfer_characteristics,
                } => {
                    clvs_sei.preferred_transfer_characteristics =
                        Some(*preferred_transfer_characteristics);
                }
                _ => {}
            }
        }
        let output_info = OutputInfo {
            mastering_display: clvs_sei.mastering_display,
            content_light_level: clvs_sei.content_light_level,
            preferred_transfer_characteristics: clvs_sei.preferred_transfer_characteristics,
            ..OutputInfo::from_sps(&sps)
        };

        // §8.3.1 — prevTid0Pic update happens for the *decoded*
        // picture below (after RASL discard), before the next call.

        // --- per-slice RPL resolution + DPB retention ---------------
        // Resolve each slice's slots against the same DPB. Markings
        // for a given picture must agree across both lists and all slices.
        let header_rpls_of = |sh: &StatefulSliceHeader| -> Option<[HeaderRefPicList; 2]> {
            sh.sh_ref_pic_lists
                .clone()
                .or_else(|| ph.ref_pic_lists.clone())
        };

        let build_lists = |sh: &StatefulSliceHeader| -> Result<[Vec<BuiltRefPicEntry>; 2]> {
            match header_rpls_of(sh) {
                Some(rpls) => {
                    let mut out: [Vec<BuiltRefPicEntry>; 2] = [Vec::new(), Vec::new()];
                    for i in 0..2 {
                        out[i] = build_ref_pic_list(&RefPicListInputs {
                            current_poc: poc,
                            max_poc_lsb: max_poc_lsb as u32,
                            rpls: &rpls[i].rpls,
                            lt_info: &rpls[i].lt_info,
                        })?;
                    }
                    Ok(out)
                }
                None => Ok([Vec::new(), Vec::new()]),
            }
        };

        // --- decode ----------------------------------------------------
        let layout = CtuLayout::from_sps_pps(&sps, &pps);
        let sh0 = &pic.slices[0];

        // r453 — §8.5.6.3.2 horizontal reference wraparound:
        // §7.4.3.5 PpsRefWraparoundOffset → the §8.5.6.3 eq. 5 ClipH
        // offset in luma samples (0 = off); set per picture so every
        // reference fetch on this thread wraps horizontally.
        {
            let min_cb = 1i32
                << (sps
                    .partition_constraints
                    .log2_min_luma_coding_block_size_minus2
                    + 2);
            let wrap = if pps.pps_ref_wraparound_enabled_flag {
                (pps.pps_pic_width_in_luma_samples as i32 / min_cb
                    - pps.pps_pic_width_minus_wraparound_offset as i32)
                    * min_cb
            } else {
                0
            };
            // `H266_DBG_WRAP=off` — triage aid: decode as if the PPS
            // flag were 0.
            let wrap = if crate::dbg_env::var_os("H266_DBG_WRAP").is_some_and(|v| v == "off") {
                0
            } else {
                wrap
            };
            crate::inter::set_ref_wraparound(wrap);
        }
        // r452 — §8.5.6.6.1 `weightedPredFlag` base per slice: the
        // explicit tables (PH-carried under `pps_wp_info_in_ph_flag`,
        // else the slice header's own `pred_weight_table()`) are bound
        // per slice below.
        let explicit_wp_for = |sh: &StatefulSliceHeader| -> Result<Option<ExplicitWpTables>> {
            let weighted = (pps.pps_weighted_pred_flag && sh.sh_slice_type == SliceType::P)
                || (pps.pps_weighted_bipred_flag && sh.sh_slice_type == SliceType::B);
            if !weighted {
                return Ok(None);
            }
            let table = if pps.pps_wp_info_in_ph_flag {
                &ph.pred_weight_table
            } else {
                sh.sh_pred_weight_table.as_ref().ok_or_else(|| {
                    Error::invalid(
                        "h266 stream: weighted slice without a slice-header pred_weight_table()",
                    )
                })?
            };
            Ok(Some(ExplicitWpTables::from_pred_weight_table(table)))
        };

        let cabacs: Vec<Vec<u8>> = pic
            .slices
            .iter()
            .map(|sh| {
                let mut c = sh.trailing_bits.clone();
                c.extend_from_slice(&[0u8; 64]);
                c
            })
            .collect();

        let mut walker =
            CtuWalker::begin_slice(&layout, &sps, &pps, sh0, ph.ph_qp_delta, &cabacs[0])?;
        walker.set_tile_scan(scan);

        // §7.4.3.8 — apply the PH partition-constraints override: the
        // PH values replace the SPS set for this picture, per section
        // (intra fields only when `ph_intra_slice_allowed_flag`, inter
        // fields only when `ph_inter_slice_allowed_flag` — the absent
        // sections keep the SPS values).
        if let Some(ov) = &ph.partition_override {
            let mut pc = sps.partition_constraints.clone();
            if ph.ph_intra_slice_allowed_flag {
                pc.log2_diff_min_qt_min_cb_intra_slice_luma =
                    ov.log2_diff_min_qt_min_cb_intra_slice_luma;
                pc.max_mtt_hierarchy_depth_intra_slice_luma =
                    ov.max_mtt_hierarchy_depth_intra_slice_luma;
                if ov.max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                    pc.log2_diff_max_bt_min_qt_intra_slice_luma =
                        ov.log2_diff_max_bt_min_qt_intra_slice_luma;
                    pc.log2_diff_max_tt_min_qt_intra_slice_luma =
                        ov.log2_diff_max_tt_min_qt_intra_slice_luma;
                } else {
                    // §7.4.3.8 inference: zero MTT depth pins MaxBt /
                    // MaxTt at MinQt (the log2 diffs read as 0).
                    pc.log2_diff_max_bt_min_qt_intra_slice_luma = 0;
                    pc.log2_diff_max_tt_min_qt_intra_slice_luma = 0;
                }
                if sps.partition_constraints.qtbtt_dual_tree_intra_flag {
                    pc.log2_diff_min_qt_min_cb_intra_slice_chroma =
                        ov.log2_diff_min_qt_min_cb_intra_slice_chroma;
                    pc.max_mtt_hierarchy_depth_intra_slice_chroma =
                        ov.max_mtt_hierarchy_depth_intra_slice_chroma;
                    if ov.max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                        pc.log2_diff_max_bt_min_qt_intra_slice_chroma =
                            ov.log2_diff_max_bt_min_qt_intra_slice_chroma;
                        pc.log2_diff_max_tt_min_qt_intra_slice_chroma =
                            ov.log2_diff_max_tt_min_qt_intra_slice_chroma;
                    } else {
                        pc.log2_diff_max_bt_min_qt_intra_slice_chroma = 0;
                        pc.log2_diff_max_tt_min_qt_intra_slice_chroma = 0;
                    }
                }
            }
            if ph.ph_inter_slice_allowed_flag {
                pc.log2_diff_min_qt_min_cb_inter_slice = ov.log2_diff_min_qt_min_cb_inter_slice;
                pc.max_mtt_hierarchy_depth_inter_slice = ov.max_mtt_hierarchy_depth_inter_slice;
                if ov.max_mtt_hierarchy_depth_inter_slice != 0 {
                    pc.log2_diff_max_bt_min_qt_inter_slice = ov.log2_diff_max_bt_min_qt_inter_slice;
                    pc.log2_diff_max_tt_min_qt_inter_slice = ov.log2_diff_max_tt_min_qt_inter_slice;
                } else {
                    pc.log2_diff_max_bt_min_qt_inter_slice = 0;
                    pc.log2_diff_max_tt_min_qt_inter_slice = 0;
                }
            }
            pc.validate(u32::from(sps.sps_log2_ctu_size_minus5) + 5)?;
            walker.set_partition_constraints(pc);
        }

        // PH-level switches.
        walker.set_loop_filter_workers(self.threads);
        walker.set_ph_mvd_l1_zero(ph.ph_mvd_l1_zero_flag);
        walker.set_ph_bdof_disabled(ph.ph_bdof_disabled_flag);
        walker.set_ph_dmvr_disabled(ph.ph_dmvr_disabled_flag);
        if crate::dbg_env::var_os("H266_DBG_TB").is_some()
            && !(vb_cols.is_empty() && vb_rows.is_empty())
        {
            eprintln!("VB dbg: cols={vb_cols:?} rows={vb_rows:?}");
        }
        walker.set_virtual_boundaries(vb_cols, vb_rows);
        walker.set_ph_prof_disabled(ph.ph_prof_disabled_flag);
        walker.set_ph_mmvd_fullpel_only(ph.ph_mmvd_fullpel_only_flag);
        walker.set_ph_joint_cbcr_sign(ph.ph_joint_cbcr_sign_flag);

        // Debug aid (shares the `H266_DBG_TB` gate): one line of
        // slice-level tool state per decoded slice for corpus triage.
        if crate::dbg_env::var_os("H266_DBG_TB").is_some() {
            eprintln!(
                "SLICE dbg: lmcs_used={} crs={} qp_y={} dep_quant={} sdh={} explicit_sl={} alf={} alf_aps={:?} cb={} cr={} cc_cb={} cc_cr={} type={:?}",
                sh0.sh_lmcs_used_flag,
                ph.ph_chroma_residual_scale_flag,
                sh0.sh_qp_delta,
                sh0.sh_dep_quant_used_flag,
                sh0.sh_sign_data_hiding_used_flag,
                sh0.sh_explicit_scaling_list_used_flag,
                sh0.sh_alf_enabled_flag,
                sh0.sh_alf_aps_id_luma,
                sh0.sh_alf_cb_enabled_flag,
                sh0.sh_alf_cr_enabled_flag,
                sh0.sh_alf_cc_cb_enabled_flag,
                sh0.sh_alf_cc_cr_enabled_flag,
                sh0.sh_slice_type,
            );
            eprintln!(
                "PH dbg: part_override={:?} qp_delta_subdiv_intra={} chroma_off_subdiv_intra={} dmvr_dis={} bdof_dis={} prof_dis={} mvd_l1_zero={} tmvp={} col_l0={} col_idx={}",
                ph.partition_override,
                ph.ph_cu_qp_delta_subdiv_intra_slice,
                ph.ph_cu_chroma_qp_offset_subdiv_intra_slice,
                ph.ph_dmvr_disabled_flag,
                ph.ph_bdof_disabled_flag,
                ph.ph_prof_disabled_flag,
                ph.ph_mvd_l1_zero_flag,
                ph.ph_temporal_mvp_enabled_flag,
                ph.ph_collocated_from_l0_flag,
                ph.ph_collocated_ref_idx,
            );
            eprintln!(
                "DBLK dbg: disabled={} beta={} tc={} cb=({},{}) cr=({},{})",
                sh0.sh_deblocking_filter_disabled_flag,
                sh0.sh_luma_beta_offset_div2,
                sh0.sh_luma_tc_offset_div2,
                sh0.sh_cb_beta_offset_div2,
                sh0.sh_cb_tc_offset_div2,
                sh0.sh_cr_beta_offset_div2,
                sh0.sh_cr_tc_offset_div2,
            );
        }
        // §7.4.8 — sh_lmcs_used_flag is per slice (LMCS_A_3 mixes on /
        // off slices in one picture): bind the PH-referenced payload
        // whenever ANY slice of the picture uses it.
        let visible = self.aps.visible(pic.layer_id, pic.temporal_id);
        let lookup = |kind, id| {
            visible.clone().find(|aps| {
                aps.aps_params_type == kind && aps.aps_adaptation_parameter_set_id == id
            })
        };
        if pic.slices.iter().any(|sh| sh.sh_lmcs_used_flag) {
            let data = lookup(ApsParamsType::Lmcs, ph.ph_lmcs_aps_id)
                .and_then(|aps| aps.lmcs_data.as_ref())
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "h266 stream: LMCS APS id {} not seen",
                        ph.ph_lmcs_aps_id
                    ))
                })?;
            walker.set_lmcs(data, ph.ph_chroma_residual_scale_flag)?;
        }
        if sh0.sh_explicit_scaling_list_used_flag {
            let data = lookup(ApsParamsType::Scaling, ph.ph_scaling_list_aps_id)
                .and_then(|aps| aps.scaling_data.as_ref())
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "h266 stream: scaling-list APS id {} not seen",
                        ph.ph_scaling_list_aps_id
                    ))
                })?;
            walker.set_scaling_list(data);
        }

        let w = pps.pps_pic_width_in_luma_samples as usize;
        let h = pps.pps_pic_height_in_luma_samples as usize;
        let mut out = PictureBuffer::with_chroma_format_bd(
            w,
            h,
            sps.sps_chroma_format_idc as u32,
            0,
            sps.bit_depth_y(),
        );

        // Bind only this picture's active slots. Each slice derives its
        // own CABAC counts and filter selections from its ordered IDs.
        walker.bind_alf_slots(visible.filter_map(|aps| {
            aps.alf_data
                .as_ref()
                .map(|data| (aps.aps_adaptation_parameter_set_id, data))
        }))?;
        // §8.3.2 / §8.3.3. Inactive entries also affect retention.
        let mut retained = std::collections::BTreeMap::new();
        for (i, sh) in pic.slices.iter().enumerate() {
            if i > 0 {
                walker.continue_slice(sh, ph.ph_qp_delta, &cabacs[i])?;
            }
            // §7.4.8 (123–124, 133–134). Each slice selects its own
            // quantization-group limits from the shared picture header.
            let intra = sh.sh_slice_type == SliceType::I;
            if pps.pps_cu_qp_delta_enabled_flag {
                walker.set_cu_qp_delta_subdiv(if intra {
                    ph.ph_cu_qp_delta_subdiv_intra_slice
                } else {
                    ph.ph_cu_qp_delta_subdiv_inter_slice
                });
            }
            if sh.sh_cu_chroma_qp_offset_enabled_flag {
                walker.set_cu_chroma_qp_offset_subdiv(if intra {
                    ph.ph_cu_chroma_qp_offset_subdiv_intra_slice
                } else {
                    ph.ph_cu_chroma_qp_offset_subdiv_inter_slice
                });
            }
            let wp_tables = explicit_wp_for(sh)?;
            if crate::dbg_env::var_os("H266_DBG_WP").is_some() {
                eprintln!(
                    "WP poc={poc} slice={i} type={:?} tables={wp_tables:?}",
                    sh.sh_slice_type
                );
            }
            walker.set_explicit_wp(wp_tables);
            // Per-slice reference lists + collocated selection.
            let mut built = build_lists(sh)?;
            for entry in built.iter_mut().flatten() {
                if entry.kind == RefPicKind::InterLayer {
                    continue;
                }
                if entry.is_poc_lsb_only {
                    let mut matches = dpb
                        .iter()
                        .filter(|d| d.poc & (max_poc_lsb - 1) == entry.poc & (max_poc_lsb - 1));
                    let Some(found) = matches.next() else {
                        // An unavailable inactive slot retains no DPB picture.
                        // Active slots are checked by resolve_list below.
                        continue;
                    };
                    if matches.next().is_some() {
                        return Err(Error::invalid("h266 stream: ambiguous long-term POC LSB"));
                    }
                    entry.poc = found.poc;
                    entry.is_poc_lsb_only = false;
                }
                if retained
                    .insert(entry.poc, entry.kind)
                    .is_some_and(|kind| kind != entry.kind)
                {
                    return Err(Error::invalid(
                        "h266 stream: conflicting short- and long-term markings",
                    ));
                }
            }
            if crate::dbg_env::var_os("H266_DBG_SHQP").is_some() {
                eprintln!(
                    "SHQP poc={poc} slice={i} type={:?} shqpd={} cb={} cr={} joint={} jsign={}",
                    sh.sh_slice_type,
                    sh.sh_qp_delta,
                    sh.sh_cb_qp_offset,
                    sh.sh_cr_qp_offset,
                    sh.sh_joint_cbcr_qp_offset,
                    ph.ph_joint_cbcr_sign_flag,
                );
            }
            if sh.sh_slice_type != SliceType::I {
                let geometry = ref_geometry(&pps);
                let l0 = Self::resolve_list(
                    dpb,
                    &built[0],
                    sh.num_ref_idx_active[0] as usize,
                    geometry,
                )?;
                let l1 = Self::resolve_list(
                    dpb,
                    &built[1],
                    sh.num_ref_idx_active[1] as usize,
                    geometry,
                )?;
                if crate::dbg_env::var_os("H266_DBG_RPL").is_some() {
                    eprintln!(
                        "RPL poc={poc} slice={i} type={:?} nact=[{},{}] L0={:?} L1={:?} col_l0={} col_idx={}",
                        sh.sh_slice_type,
                        sh.num_ref_idx_active[0],
                        sh.num_ref_idx_active[1],
                        l0.iter().map(|r| r.poc).collect::<Vec<_>>(),
                        l1.iter().map(|r| r.poc).collect::<Vec<_>>(),
                        sh.sh_collocated_from_l0_flag,
                        sh.sh_collocated_ref_idx,
                    );
                }
                for (entries, pictures) in built.iter().zip([&l0, &l1]) {
                    for (entry, picture) in entries.iter().zip(pictures) {
                        if entry.kind == RefPicKind::LongTerm {
                            walker.mark_long_term_reference(picture.poc);
                        }
                    }
                }
                walker.set_ref_pic_list_l0(l0);
                walker.set_ref_pic_list_l1(l1);
                walker.set_temporal_mvp(
                    poc,
                    ph.ph_temporal_mvp_enabled_flag,
                    sh.sh_collocated_from_l0_flag,
                    sh.sh_collocated_ref_idx,
                );
            } else {
                walker.set_ref_pic_list_l0(Vec::new());
                walker.set_ref_pic_list_l1(Vec::new());
                walker.set_temporal_mvp(poc, false, true, 0);
            }
            if let Err(e) = walker.decode_picture_into(&mut out) {
                // Debug aid (`H266_DUMP_PARTIAL=dir`): keep the
                // partially reconstructed picture of a failing decode
                // for sample-level triage against an oracle.
                if let Ok(dir) = crate::dbg_env::var("H266_DUMP_PARTIAL") {
                    // Run the §8.8 filters over what was decoded so the
                    // dump compares exactly (away from the desync) with
                    // a post-filter oracle.
                    let _ = walker.apply_in_loop_filters(&mut out);
                    let mut raw: Vec<u8> = Vec::new();
                    for p in [&out.luma, &out.cb, &out.cr] {
                        for y in 0..p.height {
                            for &v in &p.samples[y * p.stride..y * p.stride + p.width] {
                                raw.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let _ = std::fs::write(format!("{dir}/partial_poc{poc}.yuv"), raw);
                }
                return Err(e);
            }
            // `H266_DBG_IGNORE_EOS` (debug aid): downgrade a slice-end
            // marker mismatch to a warning so the reconstructed picture
            // can still be inspected against the conformance sidecars.
            if crate::dbg_env::var_os("H266_DBG_IGNORE_EOS").is_some() {
                if let Err(e) = walker.finish_slice() {
                    eprintln!("finish_slice: {e}");
                }
            } else {
                walker.finish_slice()?;
            }
        }

        walker.check_picture_coverage()?;

        // §8.8. The binding is also used by the partial-picture dump.
        // `H266_DBG_NO_LF` (debug aid): skip the §8.8 in-loop filter
        // stack so the raw reconstruction can be diffed sample-level
        // against an oracle away from filtered edges.
        // Debug aid: dump the pre-filter (mapped-domain) reconstruction
        // for sample-level triage against a spec-model — the in-loop
        // filters still run afterwards, so reference pictures stay
        // byte-exact (unlike `H266_DBG_NO_LF`).
        if let Ok(dir) = crate::dbg_env::var("H266_DUMP_PREFILTER") {
            let mut raw: Vec<u8> = Vec::new();
            for p in [&out.luma, &out.cb, &out.cr] {
                for y in 0..p.height {
                    for &v in &p.samples[y * p.stride..y * p.stride + p.width] {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let cvs = cvs_idx.saturating_sub(1);
            let _ = std::fs::write(format!("{dir}/prefilter_cvs{cvs}_poc{poc}.yuv"), raw);
        }
        if crate::dbg_env::var_os("H266_DBG_NO_LF").is_none() {
            walker.apply_in_loop_filters(&mut out)?;
        }

        let motion = walker.motion_field_for_temporal();
        if crate::dbg_env::var_os("H266_DBG_TB").is_some() {
            let inter = motion
                .field
                .iter()
                .filter(|f| f.available && f.mode_inter)
                .count();
            let avail = motion.field.iter().filter(|f| f.available).count();
            eprintln!(
                "MF export dbg: poc={poc} cells={} available={avail} inter={inter}",
                motion.field.len()
            );
        }
        if let Ok(spec) = crate::dbg_env::var("H266_DBG_MFCELL") {
            if let Some((xs, ys)) = spec.split_once(',') {
                if let (Ok(x), Ok(y)) = (xs.parse::<i32>(), ys.parse::<i32>()) {
                    eprintln!(
                        "MFCELL poc={poc} ({x},{y}) {:?} ref_pocs={:?}",
                        motion.get_at_luma(x, y),
                        motion.ref_pocs_at_luma(x, y)
                    );
                }
            }
        }
        drop(walker);

        // All fallible reconstruction and filtering is complete.
        self.started = true;
        self.cvs_idx = cvs_idx;
        self.clvs_sei = clvs_sei;
        self.last_output_info = Some(output_info);
        if is_clvss {
            self.dpb.clear();
            self.prev_tid0 = None;
            self.clvss_pending = false;
            self.discard_rasl = is_irap && !is_idr;
        } else if is_irap || pic.nal_type == NalUnitType::GdrNut {
            self.discard_rasl = false;
        }

        // §8.3.3-style retention: keep only pictures the just-decoded
        // picture's RPL union still names (the spec marks everything
        // else "unused for reference" when the lists are built).
        if !retained.is_empty() {
            self.dpb.retain(|d| retained.contains_key(&d.poc));
        }

        // Store the current picture for future reference.
        self.dpb.push(DpbEntry {
            poc,
            frame: std::sync::Arc::new(out.clone()),
            motion: Some(std::sync::Arc::new(motion)),
            geometry: ref_geometry(&pps),
        });

        // prevTid0Pic (§8.3.1).
        if pic.temporal_id == 0
            && !matches!(pic.nal_type, NalUnitType::RaslNut | NalUnitType::RadlNut)
        {
            let lsb = ph.ph_pic_order_cnt_lsb;
            let msb = poc - lsb as i32;
            self.prev_tid0 = Some((lsb, msb));
        }

        // Conformance crop (§7.4.3.5: the PPS window applies when
        // present; a PPS at the SPS max size inherits the SPS window).
        let (sub_w, sub_h) = match sps.sps_chroma_format_idc {
            1 => (2usize, 2usize),
            2 => (2, 1),
            _ => (1, 1),
        };
        let win = pps
            .conformance_window
            .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
            .or_else(|| {
                sps.conformance_window
                    .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
            });
        let (left, top, right, bottom) = win
            .map(|(l, t, r, b)| {
                (
                    l as usize * sub_w,
                    t as usize * sub_h,
                    r as usize * sub_w,
                    b as usize * sub_h,
                )
            })
            .unwrap_or((0, 0, 0, 0));
        let crop_w = w - left - right;
        let crop_h = h - top - bottom;

        // Decoded picture hash (Rec. ITU-T H.274 §8.8) over the whole
        // decoded picture, before the conformance crop.
        let hash_status = if self.verify_picture_hash {
            sei.iter().find_map(|m| match m {
                SeiPayload::DecodedPictureHash(msg) => crate::picture_hash::verify(
                    msg,
                    &out,
                    w,
                    h,
                    sps.sps_chroma_format_idc,
                    sps.bit_depth_y(),
                ),
                _ => None,
            })
        } else {
            None
        };

        sink(DecodedPicture {
            cvs_idx: self.cvs_idx.saturating_sub(1),
            poc,
            output_flag: ph.ph_pic_output_flag,
            frame: out,
            crop: (left, top, crop_w, crop_h),
            chroma_format_idc: sps.sps_chroma_format_idc,
            bit_depth: sps.bit_depth_y(),
            output_info,
            sei,
            hash_status,
        });
        Ok(())
    }
}

/// A copy of a cached error (the error type does not clone).
fn replay_error(e: &Error) -> Error {
    match e {
        Error::InvalidData(m) => Error::InvalidData(m.clone()),
        Error::Unsupported(m) => Error::Unsupported(m.clone()),
        Error::ResourceExhausted(m) => Error::ResourceExhausted(m.clone()),
        other => Error::invalid(other.to_string()),
    }
}

/// §7.4.3.5 cross-checks of a PPS against the SPS it activates — the
/// relations the picture decode relies on (picture size inside the SPS
/// maximum and on the minimum-coding-block grid, conformance window
/// inside the picture, wraparound offset inside its range). The PPS
/// parser cannot check these on its own: it does not see the SPS.
fn check_pps_against_sps(sps: &SeqParameterSet, pps: &PicParameterSet) -> Result<()> {
    let (w, h) = (
        pps.pps_pic_width_in_luma_samples,
        pps.pps_pic_height_in_luma_samples,
    );
    let min_cb_log2 = sps
        .partition_constraints
        .log2_min_luma_coding_block_size_minus2
        + 2;
    let unit = 8u32.max(1 << min_cb_log2);
    if w > sps.sps_pic_width_max_in_luma_samples
        || h > sps.sps_pic_height_max_in_luma_samples
        || w % unit != 0
        || h % unit != 0
    {
        return Err(Error::invalid(format!(
            "h266 stream: PPS picture size {w}x{h} does not fit the SPS ({}x{} maximum, {unit}-sample grid)",
            sps.sps_pic_width_max_in_luma_samples, sps.sps_pic_height_max_in_luma_samples
        )));
    }
    if !sps.sps_res_change_in_clvs_allowed_flag
        && (w != sps.sps_pic_width_max_in_luma_samples
            || h != sps.sps_pic_height_max_in_luma_samples)
    {
        return Err(Error::invalid(
            "h266 stream: PPS picture size differs from the SPS maximum without resolution change",
        ));
    }
    let win = pps
        .conformance_window
        .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
        .or_else(|| {
            sps.conformance_window
                .map(|c| (c.left_offset, c.top_offset, c.right_offset, c.bottom_offset))
        });
    if let Some((left, top, right, bottom)) = win {
        let (sub_w, sub_h): (u64, u64) = match sps.sps_chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        if sub_w * (u64::from(left) + u64::from(right)) >= u64::from(w)
            || sub_h * (u64::from(top) + u64::from(bottom)) >= u64::from(h)
        {
            return Err(Error::invalid(
                "h266 stream: conformance window exceeds the picture",
            ));
        }
    }
    if pps.pps_ref_wraparound_enabled_flag {
        // §7.4.3.5: pps_pic_width_minus_wraparound_offset <=
        // ( width / MinCbSizeY ) − ( CtbSizeY / MinCbSizeY ) − 2.
        let ctb_log2 = u32::from(sps.sps_log2_ctu_size_minus5) + 5;
        let cap = i64::from(w >> min_cb_log2) - i64::from(1u32 << (ctb_log2 - min_cb_log2)) - 2;
        if i64::from(pps.pps_pic_width_minus_wraparound_offset) > cap {
            return Err(Error::invalid(format!(
                "h266 stream: pps_pic_width_minus_wraparound_offset out of range ({})",
                pps.pps_pic_width_minus_wraparound_offset
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // VTM 24.0 lowdelay_P, QP 28, 128x64 8-bit 4:2:0, CTU 64,
    // SliceLevelAlf=1, CCALF=1, TMVP=1, WPP/RPR/LMCS disabled.
    // Join independent single-tile subpictures from two synthetic
    // moving gradients with identical SPS, PPS and PH. Renumber the
    // right APS and SH references from 7 to 6, leaving CABAC intact.
    // Only the right slice enables CC-ALF. DecoderApp checked all
    // three combined per-plane MD5s against the source reconstructions.
    const TWO_IDS: &[u8] = include_bytes!("../tests/data/vtm-subpicture-alf-ids.vvc");

    #[test]
    fn alf_slice_ids_are_resolved_at_their_own_ctbs() {
        let mut dec = StreamDecoder::new();
        dec.set_verify_picture_hash(true);
        let mut seen = Vec::new();
        dec.decode_annex_b(TWO_IDS, &mut |pic| {
            assert!(matches!(pic.hash_status, Some(PictureHashStatus::Match(_))));
            seen.push(pic.poc);
        })
        .unwrap();
        assert_eq!(seen, [0, 1, 2]);

        // Missing slot 6 must not borrow slot 7 from the other slice,
        // or the previous stream's slot from a different decoder.
        let missing = [&TWO_IDS[..183], &TWO_IDS[241..]].concat();
        let mut fresh = StreamDecoder::new();
        assert!(
            fresh
                .decode_annex_b(&missing, &mut |_| panic!("incomplete APS binding"))
                .is_err()
        );
    }

    fn suffix(raw: &[u8], slot: u8) -> Vec<u8> {
        let mut suffix = raw.to_vec();
        assert_eq!(suffix[1], 0x89);
        suffix[1] = 0x91;
        suffix[2] = slot;
        suffix
    }

    #[test]
    fn aps_types_have_independent_slots() {
        use crate::encoder::BitWriter;
        let nal = iter_annex_b(TWO_IDS).nth(2).unwrap();
        let mut alf = extract_rbsp(nal.payload());
        alf[0] = 2; // ALF, id 2
        let mut bits = BitWriter::new();
        bits.write_bits(1, 3); // LMCS
        bits.write_bits(2, 5); // id 2
        bits.write_bit(0); // monochrome payload
        bits.write_ue(0); // first bin
        bits.write_ue(0); // last bin 15
        bits.write_ue(0); // one bit per delta
        bits.write_bits(0, 16);
        bits.write_bit(0); // no extension
        bits.rbsp_trailing_bits();
        let mut pool = ApsPool::default();
        pool.stage(nal.header, &alf).unwrap();
        pool.stage(nal.header, &bits.into_bytes()).unwrap();
        assert_eq!(pool.visible(0, 0).count(), 2);
        assert_eq!(pool.visible(1, 0).count(), 0);
        pool.commit();
        assert!(pool.active.iter().all(|s| s.set.payload.is_empty()));
    }

    #[test]
    fn pending_aps_budget_is_released_on_commit_and_error() {
        let mut dec = StreamDecoder::new();
        let mut reject = |_: DecodedPicture| panic!("APS is not a picture");
        let nal = iter_annex_b(TWO_IDS).nth(2).unwrap();
        let n = extract_rbsp(nal.payload()).len();
        let mut other = nal.raw.to_vec();
        other[2] = 1; // distinct ALF slot
        // Inflate only the unparsed tail. Account in RBSP bytes,
        // excluding start codes, NAL headers and emulation prevention.
        other.resize(other.len() + MAX_PENDING_APS_BYTES - 2 * n + 1, 0x55);
        dec.push_nal(nal.raw, &mut reject).unwrap();
        assert!(matches!(
            dec.push_nal(&other, &mut reject),
            Err(Error::ResourceExhausted(_))
        ));
        assert!(dec.aps.pending.is_empty());
        dec.finish_picture(&mut reject).unwrap();
        assert!(dec.aps.active.is_empty());

        other.pop(); // exactly the cumulative limit
        for _ in 0..2 {
            for raw in [nal.raw, &other, &other] {
                dec.push_nal(raw, &mut reject).unwrap();
            }
            assert_eq!(dec.aps.pending.len(), 2);
            dec.finish_picture(&mut reject).unwrap();
            assert!(dec.aps.pending.is_empty());
            assert_eq!(dec.aps.active.len(), 2);
            assert!(
                dec.aps
                    .active
                    .iter()
                    .all(|slot| slot.set.payload.capacity() == 0)
            );
        }
    }

    #[test]
    fn suffix_aps_before_hash_takes_effect_only_in_the_next_picture() {
        let ns: Vec<_> = iter_annex_b(TWO_IDS).map(|n| n.raw).collect();
        let mut dec = StreamDecoder::new();
        dec.set_verify_picture_hash(true);
        let mut seen = Vec::new();
        let mut sink = |pic: DecodedPicture| {
            assert!(matches!(pic.hash_status, Some(PictureHashStatus::Match(_))));
            seen.push((pic.cvs_idx, pic.poc));
        };
        // §7.4.2.4.4 permits a prefix after a standalone PH. Repeat
        // slot 7 and signal 6 after the PH but before its first slice.
        for i in [0, 1, 2, 4, 2, 3, 5, 6] {
            dec.push_nal(ns[i], &mut sink).unwrap();
        }
        // Exchange slots by suffix. Neither change applies to the
        // current IDR. Its original DPH still follows the suffixes.
        dec.push_nal(&suffix(ns[2], 6), &mut sink).unwrap();
        dec.push_nal(&suffix(ns[3], 7), &mut sink).unwrap();
        dec.push_nal(ns[7], &mut sink).unwrap();
        // Repeat the IDR without prefix APSs. Flip only the luma and
        // chroma IDs and both CC IDs on the right. CABAC and DPH are
        // unchanged. DecoderApp verifies all four output pictures.
        dec.push_nal(ns[4], &mut sink).unwrap();
        for (i, raw) in ns[5..7].iter().enumerate() {
            let mut vcl = raw.to_vec();
            vcl[3] ^= 0x21;
            if i == 1 {
                vcl[4] ^= 0x11;
            }
            dec.push_nal(&vcl, &mut sink).unwrap();
        }
        for &raw in &ns[7..] {
            dec.push_nal(raw, &mut sink).unwrap();
        }
        dec.finish_picture(&mut sink).unwrap();
        assert_eq!(seen, [(0, 0), (1, 0), (1, 1), (1, 2)]);
    }

    #[test]
    fn failed_picture_discards_aps_changes_and_keeps_the_prior_dpb() {
        let ns: Vec<_> = iter_annex_b(TWO_IDS).map(|n| n.raw).collect();
        let mut dec = StreamDecoder::new();
        dec.set_verify_picture_hash(true);
        let mut seen = Vec::new();
        let mut sink = |pic: DecodedPicture| {
            assert!(matches!(pic.hash_status, Some(PictureHashStatus::Match(_))));
            seen.push((pic.cvs_idx, pic.poc));
        };
        for &raw in &ns[..8] {
            dec.push_nal(raw, &mut sink).unwrap();
        }
        dec.finish_picture(&mut sink).unwrap();
        // Only the left slice. The bad suffix would remove the CC
        // coefficients required by subsequent uses of slot 6.
        for &raw in &ns[4..6] {
            dec.push_nal(raw, &mut sink).unwrap();
        }
        dec.push_nal(&suffix(ns[2], 6), &mut sink).unwrap();
        assert!(dec.finish_picture(&mut sink).is_err());
        assert!(dec.aps.pending.is_empty());
        // A prefix after the first slice cannot complete a partial
        // picture or change a later slice's APS in place.
        dec.push_nal(ns[4], &mut sink).unwrap();
        dec.push_nal(ns[5], &mut sink).unwrap();
        assert!(dec.push_nal(ns[3], &mut sink).is_err());
        // A higher TemporalId must shadow the previous slot, not
        // silently re-use the earlier, eligible APS.
        let mut high = ns[3].to_vec();
        high[1] += 1;
        dec.push_nal(&high, &mut sink).unwrap();
        for &raw in &ns[4..7] {
            dec.push_nal(raw, &mut sink).unwrap();
        }
        assert!(dec.finish_picture(&mut sink).is_err());
        // Decode the original P frames and then the original IDR
        // without prefix updates. Both DPB and APSs must be intact.
        for &raw in ns[8..].iter().chain(&ns[4..8]) {
            dec.push_nal(raw, &mut sink).unwrap();
        }
        dec.finish_picture(&mut sink).unwrap();
        assert_eq!(seen, [(0, 0), (0, 1), (0, 2), (1, 0)]);
    }

    #[test]
    fn conflicting_aps_and_out_of_order_slices_cannot_commit() {
        let ns: Vec<_> = iter_annex_b(TWO_IDS).map(|n| n.raw).collect();
        let mut dec = StreamDecoder::new();
        let mut reject = |_: DecodedPicture| panic!("invalid picture reached the sink");
        for &raw in &ns[..5] {
            dec.push_nal(raw, &mut reject).unwrap();
        }
        assert!(dec.push_nal(ns[4], &mut reject).is_err());
        assert!(dec.aps.pending.is_empty());
        let mut conflict = ns[3].to_vec();
        conflict[2] = 7;
        dec.push_nal(ns[2], &mut reject).unwrap();
        assert!(dec.push_nal(&conflict, &mut reject).is_err());
        assert!(dec.push_nal(&suffix(ns[2], 6), &mut reject).is_err());
        for &raw in &ns[..7] {
            dec.push_nal(raw, &mut reject).unwrap();
        }
        dec.push_nal(&suffix(ns[2], 6), &mut reject).unwrap();
        assert!(dec.push_nal(&suffix(ns[3], 6), &mut reject).is_err());
        dec.finish_picture(&mut reject).unwrap();
        for &raw in &ns[2..6] {
            dec.push_nal(raw, &mut reject).unwrap();
        }
        dec.push_nal(&suffix(ns[2], 6), &mut reject).unwrap();
        assert!(dec.push_nal(ns[6], &mut reject).is_err());
        assert!(dec.aps.active.is_empty());

        // A header-only configuration record survives a seek, while
        // a suffix on an abandoned picture does not.
        for &raw in &ns[2..4] {
            dec.push_nal(raw, &mut reject).unwrap();
        }
        dec.finish_picture(&mut reject).unwrap();
        for &raw in &ns[4..7] {
            dec.push_nal(raw, &mut reject).unwrap();
        }
        dec.push_nal(&suffix(ns[2], 6), &mut reject).unwrap();
        dec.reset_pictures();
        dec.set_verify_picture_hash(true);
        let mut seen = 0;
        // The PH becomes the first NAL unit, requiring a zero_byte.
        let without_prefix = [&[0][..], &TWO_IDS[241..]].concat();
        dec.decode_annex_b(&without_prefix, &mut |pic| {
            assert!(matches!(pic.hash_status, Some(PictureHashStatus::Match(_))));
            seen += 1;
        })
        .unwrap();
        assert_eq!(seen, 3);
    }
}
