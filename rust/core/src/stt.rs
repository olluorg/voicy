//! Recognition: Whisper large-v3-turbo as faster-whisper runs it, on
//! CTranslate2 (native/fwhisper.rs), with the transcript as typed data.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::native::fwhisper::{self, FasterWhisper};
use crate::native::gigaam::GigaAm;
use crate::native::whisper::Request;

pub const STT_SAMPLE_RATE: u32 = 16000;

#[derive(Clone, Debug)]
pub struct SttConfig {
    /// The CTranslate2 model directory; by default large-v3-turbo from the cache.
    pub dir: Option<PathBuf>,
    /// Silero, for `live`; by default from the cache, if it is there.
    pub vad: Option<PathBuf>,
    pub gpu: bool,
    /// CTranslate2's compute type; by default float16 on the GPU, int8 on the CPU.
    pub compute_type: Option<String>,
}

impl Default for SttConfig {
    fn default() -> Self {
        SttConfig { dir: None, vad: None, gpu: true, compute_type: None }
    }
}

impl SttConfig {
    /// What the server reads: `FORCE_CPU=1` or `STT_DEVICE=cpu` for the CPU,
    /// `STT_COMPUTE_TYPE`.
    pub fn from_env() -> Self {
        SttConfig {
            gpu: std::env::var("FORCE_CPU").as_deref() != Ok("1")
                && std::env::var("STT_DEVICE").map_or(true, |d| d.starts_with("cuda")),
            compute_type: std::env::var("STT_COMPUTE_TYPE").ok().filter(|c| !c.is_empty()),
            ..SttConfig::default()
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TranscribeOptions {
    /// ISO code; detected when None.
    pub language: Option<String>,
    /// Text that sets the context: the previous phrase, names, the subject.
    pub prompt: Option<String>,
    /// Terms to be heard as written: Kafka, not «кавка».
    pub hotwords: Vec<String>,
    pub temperature: f32,
    /// Words with their times and probabilities (`Segment::words`); costs an
    /// alignment pass after decoding.
    pub word_timestamps: bool,
    /// Into English instead of the language spoken.
    pub translate: bool,
    /// A phrase of a live conversation: silence cut out by Silero, no
    /// conditioning on the text before.
    pub live: bool,
    /// Faster and a little less accurate: beam 2 instead of 5.
    pub draft: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub word: String,
    /// How sure the recogniser is of the word, 0–1: the mean of its tokens'
    /// probabilities, as faster-whisper counts it; 0 when the word has no
    /// tokens of its own. A mangled term shows here.
    #[serde(default)]
    pub probability: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Empty unless `word_timestamps` was asked for.
    #[serde(default)]
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transcript {
    pub text: String,
    pub language: String,
    pub language_probability: f64,
    /// Seconds of audio heard.
    pub duration: f64,
    pub segments: Vec<Segment>,
}

impl Transcript {
    pub fn srt(&self) -> String {
        subtitles(self.segments.iter().map(|s| (s.start, s.end, s.text.as_str())), false)
    }

    pub fn vtt(&self) -> String {
        subtitles(self.segments.iter().map(|s| (s.start, s.end, s.text.as_str())), true)
    }
}

fn srt_time(t: f64) -> String {
    let (h, rem) = ((t / 3600.0).floor(), t % 3600.0);
    let (m, s) = ((rem / 60.0).floor(), rem % 60.0);
    format!("{:02}:{:02}:{:02},{:03}", h as i64, m as i64, s as i64, ((s % 1.0) * 1000.0) as i64)
}

/// (start, end, text) as SubRip, or as WebVTT when `vtt`.
pub fn subtitles<'a>(segments: impl Iterator<Item = (f64, f64, &'a str)>, vtt: bool) -> String {
    let mut lines = if vtt { vec!["WEBVTT".to_string(), String::new()] } else { vec![] };
    for (i, (start, end, text)) in segments.enumerate() {
        if vtt {
            lines.push(format!("{} --> {}", srt_time(start).replace(',', "."), srt_time(end).replace(',', ".")));
        } else {
            lines.push((i + 1).to_string());
            lines.push(format!("{} --> {}", srt_time(start), srt_time(end)));
        }
        lines.push(text.into());
        lines.push(String::new());
    }
    lines.join("\n")
}

enum SttBackend {
    Whisper(FasterWhisper),
    GigaAm(GigaAm),
}

pub struct Stt {
    engine: SttBackend,
}

impl Stt {
    /// Load the model: seconds, and 1.5 GB of memory on the GPU. Asked for the
    /// GPU where CUDA sees none, it loads on the CPU — and so on any backend
    /// but CUDA: CTranslate2 has no other GPU.
    pub fn load(cfg: &SttConfig) -> anyhow::Result<Stt> {
        if std::env::var("STT_ENGINE").as_deref() == Ok("gigaam") {
            let name = std::env::var("STT_MODEL").ok().filter(|s| !s.is_empty());
            return Self::load_gigaam_with_gpu(name.as_deref(), cfg.dir.clone(), cfg.vad.clone(), cfg.gpu);
        }
        let models = crate::cache_dir().join("models");
        let dir = cfg.dir.clone().unwrap_or_else(|| models.join("whisper").join("faster-whisper-large-v3-turbo"));
        anyhow::ensure!(dir.join("model.bin").is_file(), "no Whisper model in {} — voicy setup models", dir.display());
        let vad = cfg.vad.clone().or_else(|| Some(models.join("vad").join("silero_vad_v6.onnx")).filter(|p| p.is_file()));
        Ok(Stt { engine: SttBackend::Whisper(FasterWhisper::load(&dir, vad.as_deref(), crate::native::use_cuda(cfg.gpu), cfg.compute_type.as_deref())?) })
    }

    /// Load lightweight Russian GigaAM-v3 INT8 ONNX model (uses GPU if available unless FORCE_CPU=1).
    pub fn load_gigaam(model_name: Option<&str>, dir: Option<PathBuf>, vad: Option<PathBuf>) -> anyhow::Result<Stt> {
        Self::load_gigaam_with_gpu(model_name, dir, vad, SttConfig::from_env().gpu)
    }

    /// Load lightweight Russian GigaAM-v3 INT8 ONNX model with explicit GPU toggle.
    pub fn load_gigaam_with_gpu(model_name: Option<&str>, dir: Option<PathBuf>, vad: Option<PathBuf>, gpu: bool) -> anyhow::Result<Stt> {
        let name = model_name.unwrap_or("v3_e2e_ctc");
        let models = crate::cache_dir().join("models");
        let gdir = dir.unwrap_or_else(|| models.join("gigaam"));
        let model = gdir.join(format!("{name}.int8.onnx"));
        let vocab_name = if name == "v3_ctc" { "v3_vocab.txt" } else { "v3_e2e_ctc_vocab.txt" };
        let vocab = gdir.join(vocab_name);
        anyhow::ensure!(model.is_file() && vocab.is_file(), "no GigaAM model in {} — voicy setup --stt-lite", gdir.display());
        let vad = vad.or_else(|| Some(models.join("vad").join("silero_vad_v6.onnx")).filter(|p| p.is_file()));
        Ok(Stt { engine: SttBackend::GigaAm(GigaAm::load(&model, &vocab, vad.as_deref(), name, gpu)?) })
    }

    pub fn device(&self) -> &str {
        match &self.engine {
            SttBackend::Whisper(e) => &e.device,
            SttBackend::GigaAm(e) => &e.device,
        }
    }

    pub fn compute_type(&self) -> &str {
        match &self.engine {
            SttBackend::Whisper(e) => &e.compute_type,
            SttBackend::GigaAm(_) => "int8",
        }
    }

    /// 16 kHz mono samples → text.
    pub fn transcribe(&self, samples: &[f32], o: &TranscribeOptions) -> anyhow::Result<Transcript> {
        self.transcribe_with(samples, o, |_, _, _| true)?.ok_or_else(|| anyhow::anyhow!("stopped"))
    }

    /// Any file a phone, a browser or a recorder makes — wav, mp3, flac, ogg,
    /// opus, webm, mp4 — → text.
    pub fn transcribe_file(&self, bytes: &[u8], o: &TranscribeOptions) -> anyhow::Result<Transcript> {
        let mut samples = crate::audio::decode(bytes, STT_SAMPLE_RATE)?;
        if matches!(&self.engine, SttBackend::Whisper(_)) {
            // как faster-whisper читает файл: через 16-битные отсчёты
            fwhisper::through_s16(&mut samples);
        }
        self.transcribe(&samples, o)
    }

    /// The same as `transcribe`, telling `on_segment` each segment as it is
    /// heard: (where it ends, s; the whole duration, s; its text). It returns
    /// false to stop, and then the result is None.
    pub fn transcribe_with(&self, samples: &[f32], o: &TranscribeOptions,
                           mut on_segment: impl FnMut(f64, f64, &str) -> bool) -> anyhow::Result<Option<Transcript>> {
        let hotwords = (!o.hotwords.is_empty()).then_some(o.hotwords.as_slice());
        let req = Request {
            language: o.language.as_deref(),
            prompt: o.prompt.as_deref(),
            hotwords,
            temperature: o.temperature,
            word_timestamps: o.word_timestamps,
            translate: o.translate,
            live: o.live,
            draft: o.draft,
        };
        let res = match &self.engine {
            SttBackend::Whisper(e) => e.transcribe(samples, &req, &mut on_segment)?,
            SttBackend::GigaAm(e) => e.transcribe(samples, &req, &mut on_segment)?,
        };
        match res {
            Some(v) => Ok(Some(serde_json::from_value(v)?)),
            None => Ok(None),
        }
    }
}

#[cfg(feature = "tokio")]
impl Stt {
    /// `load` on the blocking pool.
    pub async fn load_async(cfg: SttConfig) -> anyhow::Result<Stt> {
        tokio::task::spawn_blocking(move || Stt::load(&cfg)).await?
    }

    /// `transcribe_file` on the blocking pool.
    pub async fn transcribe_file_async(self: std::sync::Arc<Self>, bytes: Vec<u8>, o: TranscribeOptions)
                                       -> anyhow::Result<Transcript> {
        tokio::task::spawn_blocking(move || self.transcribe_file(&bytes, &o)).await?
    }

    /// `transcribe` on the blocking pool.
    pub async fn transcribe_async(self: std::sync::Arc<Self>, samples: Vec<f32>, o: TranscribeOptions)
                                  -> anyhow::Result<Transcript> {
        tokio::task::spawn_blocking(move || self.transcribe(&samples, &o)).await?
    }
}
