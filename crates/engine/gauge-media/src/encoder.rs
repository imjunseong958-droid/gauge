//! Hardware encoder capability discovery and explicit selection.
//!
//! Defines the native encoder selection policy. Hardware is never selected
//! unless the caller opts in with `prefer_hardware`.

use serde::{Deserialize, Serialize};

pub const SOFTWARE_H264: &str = "libx264";
pub const SOFTWARE_H264_FALLBACK: &str = "libopenh264";
pub const SOFTWARE_H264_LAST_RESORT: &str = "mpeg4";
pub const SOFTWARE_HEVC: &str = "libx265";
pub const SOFTWARE_HEVC_FALLBACK: &str = "libkvazaar";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HardwareEncoderFamily {
    Videotoolbox,
    Nvenc,
    Qsv,
    Amf,
}

impl HardwareEncoderFamily {
    pub const ALL: [Self; 4] = [Self::Videotoolbox, Self::Nvenc, Self::Qsv, Self::Amf];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Videotoolbox => "videotoolbox",
            Self::Nvenc => "nvenc",
            Self::Qsv => "qsv",
            Self::Amf => "amf",
        }
    }

    pub fn encoder_name(self, codec: VideoCodec) -> &'static str {
        match (self, codec) {
            (Self::Videotoolbox, VideoCodec::H264) => "h264_videotoolbox",
            (Self::Videotoolbox, VideoCodec::Hevc) => "hevc_videotoolbox",
            (Self::Nvenc, VideoCodec::H264) => "h264_nvenc",
            (Self::Nvenc, VideoCodec::Hevc) => "hevc_nvenc",
            (Self::Qsv, VideoCodec::H264) => "h264_qsv",
            (Self::Qsv, VideoCodec::Hevc) => "hevc_qsv",
            (Self::Amf, VideoCodec::H264) => "h264_amf",
            (Self::Amf, VideoCodec::Hevc) => "hevc_amf",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoCodec {
    H264,
    Hevc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderCapability {
    pub family: HardwareEncoderFamily,
    pub encoder: String,
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderCapabilities {
    #[serde(rename = "ffmpegBin")]
    pub ffmpeg_bin: String,
    pub encoders: Vec<EncoderCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderSelection {
    pub encoder: String,
    pub hardware: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<HardwareEncoderFamily>,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct SelectEncoderOptions {
    pub prefer_hardware: bool,
    pub preference: Vec<HardwareEncoderFamily>,
    pub codec: VideoCodec,
    pub software_encoder: String,
}

impl Default for SelectEncoderOptions {
    fn default() -> Self {
        Self {
            prefer_hardware: false,
            preference: HardwareEncoderFamily::ALL.to_vec(),
            codec: VideoCodec::H264,
            software_encoder: SOFTWARE_H264.to_string(),
        }
    }
}

/// Parse a captured `ffmpeg -encoders` listing without running a process.
pub fn parse_encoder_capabilities(output: &str, ffmpeg_bin: &str) -> EncoderCapabilities {
    let mut encoders = Vec::with_capacity(HardwareEncoderFamily::ALL.len() * 2);
    for family in HardwareEncoderFamily::ALL {
        for codec in [VideoCodec::H264, VideoCodec::Hevc] {
            let encoder = family.encoder_name(codec);
            let available = encoder_listed(output, encoder);
            encoders.push(EncoderCapability {
                family,
                encoder: encoder.to_string(),
                available,
                reason: (!available).then(|| "Encoder was not listed by ffmpeg".into()),
            });
        }
    }
    EncoderCapabilities {
        ffmpeg_bin: ffmpeg_bin.to_string(),
        encoders,
        raw: Some(output.to_string()),
    }
}

pub fn encoder_listed(output: &str, name: &str) -> bool {
    output
        .lines()
        .any(|line| line.split_whitespace().any(|token| token == name))
}

/// Choose the best software encoder present in an `ffmpeg -encoders` listing for `codec`.
///
/// Prefers `libx264` / `libx265` when installed, and falls back to LGPL/BSD encoders
/// (`libopenh264`, `libkvazaar`, `mpeg4`) when running against an LGPL FFmpeg build.
pub fn select_software_encoder(listing: &str, codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => {
            if encoder_listed(listing, SOFTWARE_H264) {
                SOFTWARE_H264
            } else if encoder_listed(listing, SOFTWARE_H264_FALLBACK) {
                SOFTWARE_H264_FALLBACK
            } else {
                SOFTWARE_H264_LAST_RESORT
            }
        }
        VideoCodec::Hevc => {
            if encoder_listed(listing, SOFTWARE_HEVC) {
                SOFTWARE_HEVC
            } else if encoder_listed(listing, SOFTWARE_HEVC_FALLBACK) {
                SOFTWARE_HEVC_FALLBACK
            } else if encoder_listed(listing, SOFTWARE_H264_FALLBACK) {
                SOFTWARE_H264_FALLBACK
            } else {
                SOFTWARE_H264_LAST_RESORT
            }
        }
    }
}

/// Replace `options.software_encoder` with the best available software encoder for
/// `options.codec` when `options.software_encoder` is absent from `listing`.
pub fn with_available_software_encoder(
    listing: &str,
    options: &SelectEncoderOptions,
) -> SelectEncoderOptions {
    if encoder_listed(listing, &options.software_encoder) {
        return options.clone();
    }
    let mut resolved = options.clone();
    resolved.software_encoder = select_software_encoder(listing, options.codec).to_string();
    resolved
}

/// Software encode arguments for `encoder` at quality `crf` (0..=51) and speed `preset`.
pub fn software_encode_args(encoder: &str, crf: u8, preset: &str) -> Vec<String> {
    match encoder {
        SOFTWARE_H264_FALLBACK => {
            let qp = crf.clamp(1, 51).to_string();
            vec![
                "-c:v".into(),
                encoder.into(),
                "-coder".into(),
                "cabac".into(),
                "-rc_mode".into(),
                "quality".into(),
                "-qmin".into(),
                qp.clone(),
                "-qmax".into(),
                qp,
            ]
        }
        SOFTWARE_HEVC_FALLBACK => vec![
            "-c:v".into(),
            encoder.into(),
            "-kvazaar-params".into(),
            format!("qp={}", crf.clamp(1, 51)),
        ],
        SOFTWARE_H264_LAST_RESORT => {
            let qscale = ((u16::from(crf.clamp(1, 51)) * 30 / 51) + 1).clamp(1, 31);
            vec![
                "-c:v".into(),
                encoder.into(),
                "-q:v".into(),
                qscale.to_string(),
            ]
        }
        _ => vec![
            "-c:v".into(),
            encoder.into(),
            "-crf".into(),
            crf.to_string(),
            "-preset".into(),
            preset.into(),
        ],
    }
}

pub fn select_video_encoder(
    capabilities: &[EncoderCapability],
    options: &SelectEncoderOptions,
) -> EncoderSelection {
    let software = options.software_encoder.as_str();
    if !options.prefer_hardware {
        return EncoderSelection {
            encoder: software.to_string(),
            hardware: false,
            family: None,
            reason: "Hardware encoding is opt-in".into(),
        };
    }
    for family in &options.preference {
        let encoder = family.encoder_name(options.codec);
        if capabilities
            .iter()
            .any(|entry| entry.family == *family && entry.encoder == encoder && entry.available)
        {
            return EncoderSelection {
                encoder: encoder.to_string(),
                hardware: true,
                family: Some(*family),
                reason: format!("{} encoder selected", family.as_str()),
            };
        }
    }
    EncoderSelection {
        encoder: software.to_string(),
        hardware: false,
        family: None,
        reason: "No requested hardware encoder is available; software fallback selected".into(),
    }
}

/// Result of trying to open a listed hardware encoder on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderProbeOutcome {
    Opens,
    Failed,
    TimedOut,
}

/// Mark the listed hardware encoders that do not open as unavailable, in
/// the order `options` prefers them, stopping at the first that opens:
/// FFmpeg builds list NVENC, QSV, and AMF whether or not the machine has
/// the hardware and its driver. `opens` tries one family's encoder.
pub fn keep_encoders_that_open(
    capabilities: &mut [EncoderCapability],
    options: &SelectEncoderOptions,
    mut opens: impl FnMut(HardwareEncoderFamily) -> bool,
) {
    keep_encoders_that_open_with_outcome(capabilities, options, |family| {
        if opens(family) {
            EncoderProbeOutcome::Opens
        } else {
            EncoderProbeOutcome::Failed
        }
    });
}

/// Like [`keep_encoders_that_open`], distinguishing a probe that timed out from one that failed.
pub fn keep_encoders_that_open_with_outcome(
    capabilities: &mut [EncoderCapability],
    options: &SelectEncoderOptions,
    mut probe: impl FnMut(HardwareEncoderFamily) -> EncoderProbeOutcome,
) {
    if !options.prefer_hardware {
        return;
    }
    for family in &options.preference {
        let encoder = family.encoder_name(options.codec);
        let Some(capability) = capabilities
            .iter_mut()
            .find(|entry| entry.family == *family && entry.encoder == encoder && entry.available)
        else {
            continue;
        };
        match probe(*family) {
            EncoderProbeOutcome::Opens => return,
            EncoderProbeOutcome::Failed => {
                capability.available = false;
                capability.reason =
                    Some("Encoder is listed but does not open on this machine".into());
            }
            EncoderProbeOutcome::TimedOut => {
                capability.available = false;
                capability.reason = Some("Encoder probe timed out on this machine".into());
            }
        }
    }
}

pub fn encoder_args(selection: &EncoderSelection) -> Vec<String> {
    vec!["-c:v".into(), selection.encoder.clone()]
}

/// Full encode argv: codec plus laptop-friendly quality flags.
pub fn encode_output_args(
    selection: &EncoderSelection,
    software_crf: u8,
    software_preset: &str,
) -> Vec<String> {
    if selection.hardware {
        let mut args = encoder_args(selection);
        match selection.family {
            Some(HardwareEncoderFamily::Videotoolbox) => {
                args.extend(["-q:v".into(), "65".into()]);
            }
            Some(HardwareEncoderFamily::Nvenc) => {
                args.extend([
                    "-rc".into(),
                    "constqp".into(),
                    "-qp".into(),
                    software_crf.to_string(),
                    "-preset".into(),
                    "p4".into(),
                ]);
            }
            Some(HardwareEncoderFamily::Qsv) => {
                args.extend([
                    "-global_quality".into(),
                    software_crf.to_string(),
                    "-preset".into(),
                    "veryfast".into(),
                ]);
            }
            Some(HardwareEncoderFamily::Amf) => {
                args.extend([
                    "-rc".into(),
                    "cqp".into(),
                    "-qp_i".into(),
                    software_crf.to_string(),
                    "-qp_p".into(),
                    software_crf.to_string(),
                    "-quality".into(),
                    "speed".into(),
                ]);
            }
            None => {}
        }
        return args;
    }
    software_encode_args(&selection.encoder, software_crf, software_preset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_hardware_encoders_that_do_not_open_fall_through() {
        let listing = [
            " V....D h264_nvenc NVIDIA NVENC H.264 encoder",
            " V....D h264_qsv H.264 (Intel Quick Sync Video acceleration)",
            " V....D h264_amf AMD AMF H.264 Encoder",
        ]
        .join("\n");
        let options = SelectEncoderOptions {
            prefer_hardware: true,
            ..Default::default()
        };

        let mut capabilities = parse_encoder_capabilities(&listing, "ffmpeg").encoders;
        let mut tried = Vec::new();
        keep_encoders_that_open(&mut capabilities, &options, |family| {
            tried.push(family);
            family == HardwareEncoderFamily::Qsv
        });
        assert_eq!(
            tried,
            [HardwareEncoderFamily::Nvenc, HardwareEncoderFamily::Qsv]
        );
        assert_eq!(
            select_video_encoder(&capabilities, &options).encoder,
            "h264_qsv"
        );

        let mut capabilities = parse_encoder_capabilities(&listing, "ffmpeg").encoders;
        keep_encoders_that_open(&mut capabilities, &options, |_| false);
        let selection = select_video_encoder(&capabilities, &options);
        assert_eq!(selection.encoder, "libx264");
        assert!(!selection.hardware);
    }

    #[test]
    fn lgpl_listing_falls_back_to_non_gpl_software_encoders_and_flags() {
        let lgpl_listing = [
            " V....D h264_nvenc NVIDIA NVENC H.264 encoder",
            " V....D libopenh264 OpenH264 H.264 / AVC encoder",
            " V....D libkvazaar libkvazaar H.265 / HEVC",
            " V.S..D mpeg4 MPEG-4 part 2",
        ]
        .join("\n");

        assert_eq!(
            select_software_encoder(&lgpl_listing, VideoCodec::H264),
            "libopenh264"
        );
        assert_eq!(
            select_software_encoder(&lgpl_listing, VideoCodec::Hevc),
            "libkvazaar"
        );

        let options = SelectEncoderOptions {
            prefer_hardware: true,
            ..Default::default()
        };
        let resolved = with_available_software_encoder(&lgpl_listing, &options);
        let mut capabilities = parse_encoder_capabilities(&lgpl_listing, "ffmpeg").encoders;
        keep_encoders_that_open(&mut capabilities, &resolved, |_| false);
        let selection = select_video_encoder(&capabilities, &resolved);
        assert_eq!(selection.encoder, "libopenh264");
        assert!(!selection.hardware);

        let args = encode_output_args(&selection, 20, "medium");
        assert_eq!(
            args,
            [
                "-c:v",
                "libopenh264",
                "-coder",
                "cabac",
                "-rc_mode",
                "quality",
                "-qmin",
                "20",
                "-qmax",
                "20",
            ]
        );
        assert!(!args.iter().any(|arg| arg == "-crf" || arg == "-preset"));

        let hevc_args = software_encode_args("libkvazaar", 22, "medium");
        assert_eq!(
            hevc_args,
            ["-c:v", "libkvazaar", "-kvazaar-params", "qp=22"]
        );

        let minimal_listing = " V.S..D mpeg4 MPEG-4 part 2\n";
        assert_eq!(
            select_software_encoder(minimal_listing, VideoCodec::H264),
            "mpeg4"
        );
        let mpeg4_args = software_encode_args("mpeg4", 20, "medium");
        assert_eq!(mpeg4_args[0..3], ["-c:v", "mpeg4", "-q:v"]);
        assert!(!mpeg4_args
            .iter()
            .any(|arg| arg == "-crf" || arg == "-preset"));

        let gpl_listing = [
            " V....D libx264 libx264 H.264",
            " V....D libx265 libx265 H.265",
            " V....D libopenh264 OpenH264",
        ]
        .join("\n");
        assert_eq!(
            select_software_encoder(&gpl_listing, VideoCodec::H264),
            "libx264"
        );
        assert_eq!(
            select_software_encoder(&gpl_listing, VideoCodec::Hevc),
            "libx265"
        );
        let gpl_resolved = with_available_software_encoder(&gpl_listing, &options);
        assert_eq!(gpl_resolved.software_encoder, "libx264");
    }

    #[test]
    fn timed_out_hardware_encoder_probes_record_reason_and_fall_through() {
        let listing = [
            " V....D h264_nvenc NVIDIA NVENC H.264 encoder",
            " V....D h264_qsv H.264 (Intel Quick Sync Video acceleration)",
            " V....D h264_amf AMD AMF H.264 Encoder",
        ]
        .join("\n");
        let options = SelectEncoderOptions {
            prefer_hardware: true,
            ..Default::default()
        };

        let mut capabilities = parse_encoder_capabilities(&listing, "ffmpeg").encoders;
        keep_encoders_that_open_with_outcome(&mut capabilities, &options, |family| match family {
            HardwareEncoderFamily::Nvenc => EncoderProbeOutcome::Failed,
            HardwareEncoderFamily::Qsv => EncoderProbeOutcome::TimedOut,
            HardwareEncoderFamily::Amf => EncoderProbeOutcome::TimedOut,
            HardwareEncoderFamily::Videotoolbox => EncoderProbeOutcome::Failed,
        });

        let qsv = capabilities
            .iter()
            .find(|c| c.encoder == "h264_qsv")
            .unwrap();
        assert!(!qsv.available);
        assert!(
            qsv.reason
                .as_deref()
                .is_some_and(|r| r.contains("timed out")),
            "{:?}",
            qsv.reason
        );

        let selection = select_video_encoder(&capabilities, &options);
        assert_eq!(selection.encoder, "libx264");
        assert!(!selection.hardware);
    }
}
