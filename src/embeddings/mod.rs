//! Embedding providers for generating text embeddings.
//!
//! This module provides a unified interface for different embedding providers:
//! - **FastEmbed** (local, offline) - Uses ONNX models locally
//! - **Ollama** (self-hosted) - Connect to Ollama server
//! - **Voyage AI** (cloud) - Cloud-based embeddings

#[cfg(feature = "fastembed")]
pub mod fastembed;
#[cfg(feature = "ollama")]
pub mod ollama;
mod types;
#[cfg(feature = "voyage")]
pub mod voyage;

pub use types::{
    FastEmbedConfig, FastEmbedModel, OllamaConfig, OpenAIConfig, ProviderConfig, ProviderInfo,
    ProviderType, VoyageConfig,
};

#[cfg(feature = "fastembed")]
pub use fastembed::FastEmbedProvider;
#[cfg(feature = "ollama")]
pub use ollama::OllamaProvider;
#[cfg(feature = "voyage")]
pub use voyage::VoyageProvider;

use color_eyre::Result;

/// Trait for embedding providers that generate vector embeddings from text.
pub trait EmbeddingProvider: Send + Sync {
    /// Create a new provider from configuration.
    fn new(config: ProviderConfig) -> Result<Self>
    where
        Self: Sized;

    /// Get the dimension of embeddings produced by this provider.
    fn dimension(&self) -> usize;

    /// Generate an embedding for a single text.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Generate embeddings for multiple texts.
    /// Default implementation calls embed() for each text.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|text| self.embed(text)).collect()
    }

    /// Get information about this provider.
    fn info(&self) -> ProviderInfo;

    /// Check if the provider is healthy and can generate embeddings.
    fn health_check(&self) -> Result<bool>;
}

/// A wrapper around an embedding provider that implements EmbeddingProvider.
pub struct Embedder<P: EmbeddingProvider> {
    provider: P,
}

impl<P: EmbeddingProvider> Embedder<P> {
    /// Create a new embedder with the given provider.
    pub fn new(provider: P) -> Self {
        Self { provider }
    }

    /// Generate an embedding for a single text.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.provider.embed(text)
    }

    /// Generate embeddings for multiple texts.
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.provider.embed_batch(texts)
    }

    /// Get the dimension of embeddings produced by this provider.
    pub fn dimension(&self) -> usize {
        self.provider.dimension()
    }

    /// Get information about this provider.
    pub fn info(&self) -> ProviderInfo {
        self.provider.info()
    }

    /// Check if the provider is healthy.
    pub fn health_check(&self) -> Result<bool> {
        self.provider.health_check()
    }
}

impl<P: EmbeddingProvider> EmbeddingProvider for Embedder<P> {
    fn new(_config: ProviderConfig) -> Result<Self>
    where
        Self: Sized,
    {
        unimplemented!("Use Embedder::new(provider) instead")
    }

    fn dimension(&self) -> usize {
        self.provider.dimension()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.provider.embed(text)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.provider.embed_batch(texts)
    }

    fn info(&self) -> ProviderInfo {
        self.provider.info()
    }

    fn health_check(&self) -> Result<bool> {
        self.provider.health_check()
    }
}
