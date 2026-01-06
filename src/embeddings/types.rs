//! Configuration types for embedding providers.

use serde::Serialize;
use std::path::PathBuf;
use std::time::Duration;

/// Configuration for an embedding provider.
#[derive(Debug, Clone)]
pub enum ProviderConfig {
    FastEmbed(FastEmbedConfig),
    Ollama(OllamaConfig),
    Voyage(VoyageConfig),
    OpenAI(OpenAIConfig),
}

/// Configuration for FastEmbed (local ONNX-based embeddings).
#[derive(Debug, Clone)]
pub struct FastEmbedConfig {
    /// The model to use.
    pub model: FastEmbedModel,
    /// Whether to show download progress.
    pub show_download_progress: bool,
    /// Custom cache directory for models.
    pub cache_dir: Option<PathBuf>,
}

/// Configuration for Ollama (self-hosted embeddings).
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    /// Base URL of the Ollama server (e.g., "http://localhost:11434").
    pub base_url: String,
    /// Model name to use for embeddings.
    pub model: String,
    /// Request timeout.
    pub timeout: Duration,
}

/// Configuration for Voyage AI (cloud-based embeddings).
#[derive(Debug, Clone)]
pub struct VoyageConfig {
    /// API key for Voyage AI.
    pub api_key: String,
    /// Model name to use.
    pub model: String,
    /// Custom base URL (defaults to Voyage API).
    pub base_url: Option<String>,
}

/// Configuration for OpenAI-compatible embeddings.
#[derive(Debug, Clone)]
pub struct OpenAIConfig {
    /// API key.
    pub api_key: String,
    /// Model name to use.
    pub model: String,
    /// Custom base URL for OpenAI-compatible APIs.
    pub base_url: Option<String>,
}

/// Available FastEmbed models.
#[derive(Debug, Clone, Copy)]
pub enum FastEmbedModel {
    // BAAI BGE series
    BGESmallENV15,
    BGESmallENV15Q,
    BGEBaseENV15,
    BGEBaseENV15Q,
    BGELargeENV15,

    // Sentence Transformers
    AllMiniLML6V2,
    AllMiniLML12V2,

    // Nomic
    NomicEmbedTextV1,
    NomicEmbedTextV15,

    // Multilingual
    MultilingualE5Large,
}

impl FastEmbedModel {
    /// Get the embedding dimension for this model.
    pub fn dimension(&self) -> usize {
        match self {
            Self::BGESmallENV15 | Self::BGESmallENV15Q => 384,
            Self::AllMiniLML6V2 | Self::AllMiniLML12V2 => 384,
            Self::BGEBaseENV15 | Self::BGEBaseENV15Q => 768,
            Self::NomicEmbedTextV1 | Self::NomicEmbedTextV15 => 768,
            Self::BGELargeENV15 | Self::MultilingualE5Large => 1024,
        }
    }

    /// Convert to fastembed's EmbeddingModel enum.
    #[cfg(feature = "fastembed")]
    pub fn to_fastembed_model(&self) -> fastembed::EmbeddingModel {
        match self {
            Self::BGESmallENV15 => fastembed::EmbeddingModel::BGESmallENV15,
            Self::BGESmallENV15Q => fastembed::EmbeddingModel::BGESmallENV15Q,
            Self::BGEBaseENV15 => fastembed::EmbeddingModel::BGEBaseENV15,
            Self::BGEBaseENV15Q => fastembed::EmbeddingModel::BGEBaseENV15Q,
            Self::BGELargeENV15 => fastembed::EmbeddingModel::BGELargeENV15,
            Self::AllMiniLML6V2 => fastembed::EmbeddingModel::AllMiniLML6V2,
            Self::AllMiniLML12V2 => fastembed::EmbeddingModel::AllMiniLML12V2,
            Self::NomicEmbedTextV1 => fastembed::EmbeddingModel::NomicEmbedTextV1,
            Self::NomicEmbedTextV15 => fastembed::EmbeddingModel::NomicEmbedTextV15,
            Self::MultilingualE5Large => fastembed::EmbeddingModel::MultilingualE5Large,
        }
    }

    /// Get the human-readable name for this model.
    pub fn name(&self) -> &'static str {
        match self {
            Self::BGESmallENV15 => "BGE-Small-EN-V1.5",
            Self::BGESmallENV15Q => "BGE-Small-EN-V1.5-Q",
            Self::BGEBaseENV15 => "BGE-Base-EN-V1.5",
            Self::BGEBaseENV15Q => "BGE-Base-EN-V1.5-Q",
            Self::BGELargeENV15 => "BGE-Large-EN-V1.5",
            Self::AllMiniLML6V2 => "All-MiniLM-L6-V2",
            Self::AllMiniLML12V2 => "All-MiniLM-L12-V2",
            Self::NomicEmbedTextV1 => "Nomic-Embed-Text-V1",
            Self::NomicEmbedTextV15 => "Nomic-Embed-Text-V1.5",
            Self::MultilingualE5Large => "Multilingual-E5-Large",
        }
    }
}

/// Information about an embedding provider.
#[derive(Debug, Clone)]
pub struct ProviderInfo {
    /// Provider name (e.g., "FastEmbed", "Ollama").
    pub name: String,
    /// Model name being used.
    pub model: String,
    /// Embedding dimension.
    pub dimension: usize,
    /// Type of provider (local, self-hosted, cloud).
    pub provider_type: ProviderType,
    /// Maximum batch size supported (if any).
    pub max_batch_size: Option<usize>,
}

/// Type of embedding provider.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum ProviderType {
    /// Runs locally on the machine.
    Local,
    /// Self-hosted server (e.g., Ollama).
    SelfHosted,
    /// Cloud-based API.
    Cloud,
}

impl std::fmt::Display for ProviderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local => write!(f, "Local"),
            Self::SelfHosted => write!(f, "Self-Hosted"),
            Self::Cloud => write!(f, "Cloud"),
        }
    }
}
