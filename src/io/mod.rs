//! Problem input and solver progress output.

#[cfg(feature = "io")]
pub mod cbf;
#[cfg(feature = "io")]
mod conic;
#[cfg(feature = "io")]
pub mod mps;
pub(crate) mod progress;
#[cfg(feature = "io")]
pub mod sdpa;

#[cfg(feature = "io")]
fn open(path: &std::path::Path) -> std::io::Result<Box<dyn std::io::BufRead>> {
    use std::io::{BufRead, BufReader};

    let mut file = BufReader::new(std::fs::File::open(path)?);
    if file.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        Ok(Box::new(BufReader::new(
            flate2::bufread::MultiGzDecoder::new(file),
        )))
    } else {
        Ok(Box::new(file))
    }
}
