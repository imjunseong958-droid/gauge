//! Media decoding via libav (`ffmpeg-next`): video footage frames, stereo audio,
//! and embedded still images (PNG/JPEG/WebP); and, with no libav, the float frames of a
//! render model's answer ([`packets`]).
//!
//! Isolating libav bindings in this leaf crate keeps `gauge-compose` free of direct
//! `ffmpeg-next` dependencies while sharing a single decoder/sound cache.

pub mod footage;
pub mod packets;
pub mod sound;

/// A picture file's size and its texels (PNG, JPEG, or WebP), four RGBA8 bytes per pixel
/// from the top left, decoded via libav.
pub fn decode_image_rgba(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    use ffmpeg_next as ffmpeg;
    use ffmpeg_next::codec::Id;
    use ffmpeg_next::format::Pixel;
    use ffmpeg_next::software::scaling;

    footage::init()?;
    let kind = if bytes.starts_with(b"\x89PNG") {
        Id::PNG
    } else if bytes.starts_with(b"\xff\xd8") {
        Id::MJPEG
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Id::WEBP
    } else {
        return Err("it is no PNG, JPEG, or WebP".into());
    };
    let failed = |error: ffmpeg::Error| error.to_string();
    let codec = ffmpeg::decoder::find(kind).ok_or("this libav has no decoder for it")?;
    let mut decoder = ffmpeg::codec::Context::new_with_codec(codec)
        .decoder()
        .open_as(codec)
        .and_then(|opened| opened.video())
        .map_err(failed)?;
    decoder
        .send_packet(&ffmpeg::Packet::copy(bytes))
        .map_err(failed)?;
    // Some decoders hold a frame until they are told there are no more. One not told says so
    // when it is asked for the frame, below.
    let _ = decoder.send_eof();
    let mut frame = ffmpeg::frame::Video::empty();
    decoder.receive_frame(&mut frame).map_err(failed)?;
    let (width, height) = (frame.width(), frame.height());
    if width == 0 || height == 0 {
        return Err("it is empty".into());
    }
    let mut scaler = scaling::Context::get(
        frame.format(),
        width,
        height,
        Pixel::RGBA,
        width,
        height,
        scaling::Flags::POINT,
    )
    .map_err(failed)?;
    let mut out = ffmpeg::frame::Video::empty();
    scaler.run(&frame, &mut out).map_err(failed)?;
    let (width, height) = (width as usize, height as usize);
    let (stride, data) = (out.stride(0), out.data(0));
    let mut rgba = Vec::with_capacity(width * height * 4);
    for row in 0..height {
        rgba.extend_from_slice(&data[row * stride..row * stride + width * 4]);
    }
    Ok((width, height, rgba))
}
