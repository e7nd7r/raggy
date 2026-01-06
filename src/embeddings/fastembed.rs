//! FastEmbed provider for local ONNX-based embeddings.

use super::{EmbeddingProvider, ProviderConfig, ProviderInfo, ProviderType};
use color_eyre::{eyre::eyre, Result};
use fastembed::{InitOptions, TextEmbedding};
use std::sync::Mutex;

/// FastEmbed-based embedding provider using local ONNX models.
pub struct FastEmbedProvider {
    model: Mutex<TextEmbedding>,
    dimension: usize,
    model_name: String,
}

impl EmbeddingProvider for FastEmbedProvider {
    fn new(config: ProviderConfig) -> Result<Self> {
        let ProviderConfig::FastEmbed(cfg) = config else {
            return Err(eyre!("Invalid config type for FastEmbedProvider"));
        };

        let mut options = InitOptions::new(cfg.model.to_fastembed_model());
        options.show_download_progress = cfg.show_download_progress;
        if let Some(cache_dir) = cfg.cache_dir {
            options.cache_dir = cache_dir;
        }

        let model = TextEmbedding::try_new(options)
            .map_err(|e| eyre!("Failed to initialize FastEmbed model: {}", e))?;
        let dimension = cfg.model.dimension();
        let model_name = cfg.model.name().to_string();

        Ok(Self {
            model: Mutex::new(model),
            dimension,
            model_name,
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut model = self
            .model
            .lock()
            .map_err(|e| eyre!("Failed to lock model: {}", e))?;
        let embeddings = model
            .embed(vec![text.to_string()], None)
            .map_err(|e| eyre!("Failed to generate embedding: {}", e))?;
        embeddings
            .into_iter()
            .next()
            .ok_or_else(|| eyre!("No embedding returned"))
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let texts_owned: Vec<String> = texts.iter().map(|s| s.to_string()).collect();
        let mut model = self
            .model
            .lock()
            .map_err(|e| eyre!("Failed to lock model: {}", e))?;
        let embeddings = model
            .embed(texts_owned, Some(256))
            .map_err(|e| eyre!("Failed to generate batch embeddings: {}", e))?;
        Ok(embeddings)
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: "FastEmbed".to_string(),
            model: self.model_name.clone(),
            dimension: self.dimension,
            provider_type: ProviderType::Local,
            max_batch_size: Some(256),
        }
    }

    fn health_check(&self) -> Result<bool> {
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::FastEmbedModel;

    #[test]
    fn test_fastembed_model_dimensions() {
        assert_eq!(FastEmbedModel::BGESmallENV15.dimension(), 384);
        assert_eq!(FastEmbedModel::BGESmallENV15Q.dimension(), 384);
        assert_eq!(FastEmbedModel::BGEBaseENV15.dimension(), 768);
        assert_eq!(FastEmbedModel::AllMiniLML6V2.dimension(), 384);
        assert_eq!(FastEmbedModel::BGELargeENV15.dimension(), 1024);
    }

    #[test]
    fn test_invalid_config_type() {
        let config = ProviderConfig::Ollama(crate::embeddings::OllamaConfig {
            base_url: "http://localhost:11434".to_string(),
            model: "test".to_string(),
            timeout: std::time::Duration::from_secs(30),
        });

        let result = FastEmbedProvider::new(config);
        assert!(result.is_err());
    }
}
