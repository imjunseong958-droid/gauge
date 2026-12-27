use crate::PlaybackError;
use ffmpeg_next as ffmpeg;
use std::sync::OnceLock;

pub(crate) fn ensure_init() -> Result<(), PlaybackError> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    match INIT.get_or_init(|| {
        ffmpeg::init()
            .map(|()| {
                ffmpeg::log::set_level(ffmpeg::log::Level::Error);
            })
            .map_err(|error| error.to_string())
    }) {
        Ok(()) => Ok(()),
        Err(error) => Err(PlaybackError::Ffmpeg(error.clone())),
    }
}

pub(crate) fn map_error(error: ffmpeg::Error) -> PlaybackError {
    PlaybackError::Ffmpeg(error.to_string())
}

pub(crate) fn is_again(error: &ffmpeg::Error) -> bool {
    matches!(error, ffmpeg::Error::Other { errno } if *errno == ffmpeg::util::error::EAGAIN)
}

pub(crate) fn is_eof(error: &ffmpeg::Error) -> bool {
    matches!(error, ffmpeg::Error::Eof)
}

pub(crate) fn packed_f32(frame: &ffmpeg::frame::Audio) -> Result<Vec<f32>, PlaybackError> {
    let channels = frame.channels() as usize;
    let samples = frame.samples();
    let count = samples.saturating_mul(channels.max(1));
    let data = frame.data(0);
    if data.len() < count * 4 {
        return Err(PlaybackError::Ffmpeg(format!(
            "audio frame is truncated: {} bytes for {count} samples",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in data.as_chunks::<4>().0.iter().take(count) {
        out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}
