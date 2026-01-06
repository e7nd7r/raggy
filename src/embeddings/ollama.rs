//! Ollama provider for self-hosted embeddings.

use super::{EmbeddingProvider, ProviderConfig, ProviderInfo, ProviderType};
use color_eyre::{eyre::eyre, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

/// Ollama-based embedding provider.
pub struct OllamaProvider {
    client: Client,
    base_url: String,
    model: String,
    dimension: usize,
}

#[derive(Serialize)]
struct EmbedRequest {
    model: String,
    input: String,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

impl OllamaProvider {
    fn determine_dimension(model: &str) -> usize {
        match model {
            "mxbai-embed-large" => 1024,
            "nomic-embed-text" => 768,
            "all-minilm" => 384,
            _ => 768,
        }
    }
}

impl EmbeddingProvider for OllamaProvider {
    fn new(config: ProviderConfig) -> Result<Self> {
        let ProviderConfig::Ollama(cfg) = config else {
            return Err(eyre!("Invalid config type for OllamaProvider"));
        };

        let client = Client::builder().timeout(cfg.timeout).build()?;

        let dimension = Self::determine_dimension(&cfg.model);

        Ok(Self {
            client,
            base_url: cfg.base_url,
            model: cfg.model,
            dimension,
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!("{}/api/embed", self.base_url);
        let request = EmbedRequest {
            model: self.model.clone(),
            input: text.to_string(),
        };

        let rt = tokio::runtime::Runtime::new()?;
        let response = rt.block_on(async {
            self.client
                .post(&url)
                .json(&request)
                .send()
                .await?
                .error_for_status()?
                .json::<EmbedResponse>()
                .await
        })?;

        response
            .embeddings
            .into_iter()
            .next()
            .ok_or_else(|| eyre!("No embedding returned from Ollama"))
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|text| self.embed(text)).collect()
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: "Ollama".to_string(),
            model: self.model.clone(),
            dimension: self.dimension,
            provider_type: ProviderType::SelfHosted,
            max_batch_size: None,
        }
    }

    fn health_check(&self) -> Result<bool> {
        let url = format!("{}/api/tags", self.base_url);
        let rt = tokio::runtime::Runtime::new()?;
        match rt.block_on(async { self.client.get(&url).send().await }) {
            Ok(resp) => Ok(resp.status().is_success()),
            Err(_) => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::OllamaConfig;
    use std::time::Duration;

    #[test]
    fn test_ollama_initialization() {
        let config = ProviderConfig::Ollama(OllamaConfig {
            base_url: "http://localhost:11434".to_string(),
            model: "mxbai-embed-large".to_string(),
            timeout: Duration::from_secs(30),
        });

        let backend = OllamaProvider::new(config);
        assert!(backend.is_ok());

        let backend = backend.unwrap();
        assert_eq!(backend.dimension(), 1024);
    }

    #[test]
    fn test_ollama_dimension_mapping() {
        assert_eq!(OllamaProvider::determine_dimension("mxbai-embed-large"), 1024);
        assert_eq!(OllamaProvider::determine_dimension("nomic-embed-text"), 768);
        assert_eq!(OllamaProvider::determine_dimension("all-minilm"), 384);
        assert_eq!(OllamaProvider::determine_dimension("unknown"), 768);
    }

    #[test]
    fn test_ollama_info() {
        let config = ProviderConfig::Ollama(OllamaConfig {
            base_url: "http://localhost:11434".to_string(),
            model: "nomic-embed-text".to_string(),
            timeout: Duration::from_secs(30),
        });

        let backend = OllamaProvider::new(config).unwrap();
        let info = backend.info();

        assert_eq!(info.name, "Ollama");
        assert_eq!(info.model, "nomic-embed-text");
        assert_eq!(info.dimension, 768);
    }

    #[test]
    fn test_invalid_config_type() {
        let config = ProviderConfig::FastEmbed(crate::embeddings::FastEmbedConfig {
            model: crate::embeddings::FastEmbedModel::BGESmallENV15,
            show_download_progress: false,
            cache_dir: None,
        });

        let result = OllamaProvider::new(config);
        assert!(result.is_err());
    }
}
