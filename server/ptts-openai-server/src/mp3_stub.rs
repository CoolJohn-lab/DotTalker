//! Built without the `mp3` feature: no `libmp3lame` to link.

use anyhow::{Result, bail};

pub struct Mp3Encoder;

impl Mp3Encoder {
    pub fn new(_sample_rate: u32) -> Result<Self> {
        bail!("this build has no MP3 support; use wav or pcm")
    }

    pub fn encode(&mut self, _pcm: &[f32]) -> Result<Vec<u8>> {
        bail!("no MP3 support")
    }

    pub fn finish(&mut self) -> Result<Vec<u8>> {
        bail!("no MP3 support")
    }
}
