//! Voyage AI provider for cloud-based embeddings.

use super::{EmbeddingProvider, ProviderConfig, ProviderInfo, ProviderType};
use color_eyre::{eyre::eyre, Result};
use reqwest::{header, Client};
use serde::{Deserialize, Serialize};

/// Voyage AI-based embedding provider.
pub struct VoyageProvider {
    client: Client,
    base_url: String,
    model: String,
    dimension: usize,
}

#[derive(Serialize)]
struct VoyageRequest {
    model: String,
    input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_type: Option<String>,
}

#[derive(Deserialize)]
struct VoyageResponse {
    data: Vec<VoyageEmbedding>,
}

#[derive(Deserialize)]
struct VoyageEmbedding {
    embedding: Vec<f32>,
}

impl VoyageProvider {
    fn determine_dimension(model: &str) -> usize {
        match model {
            "voyage-2" => 1024,
            "voyage-code-2" => 1536,
            "voyage-lite-02-instruct" => 1024,
            _ => 1024,
        }
    }
}

impl EmbeddingProvider for VoyageProvider {
    fn new(config: ProviderConfig) -> Result<Self> {
        let ProviderConfig::Voyage(cfg) = config else {
            return Err(eyre!("Invalid config type for VoyageProvider"));
        };

        let mut headers = header::HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            header::HeaderValue::from_str(&format!("Bearer {}", cfg.api_key))?,
        );

        let client = Client::builder().default_headers(headers).build()?;

        let base_url = cfg
            .base_url
            .unwrap_or_else(|| "https://api.voyageai.com/v1".to_string());

        let dimension = Self::determine_dimension(&cfg.model);

        Ok(Self {
            client,
            base_url,
            model: cfg.model,
            dimension,
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_batch(&[text])
            .and_then(|mut v| v.pop().ok_or_else(|| eyre!("No embedding returned")))
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/embeddings", self.base_url);
        let request = VoyageRequest {
            model: self.model.clone(),
            input: texts.iter().map(|s| s.to_string()).collect(),
            input_type: Some("document".to_string()),
        };

        let rt = tokio::runtime::Runtime::new()?;
        let response = rt.block_on(async {
            self.client
                .post(&url)
                .json(&request)
                .send()
                .await?
                .error_for_status()?
                .json::<VoyageResponse>()
                .await
        })?;

        Ok(response.data.into_iter().map(|d| d.embedding).collect())
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: "Voyage AI".to_string(),
            model: self.model.clone(),
            dimension: self.dimension,
            provider_type: ProviderType::Cloud,
            max_batch_size: Some(128),
        }
    }

    fn health_check(&self) -> Result<bool> {
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::VoyageConfig;

    #[test]
    fn test_voyage_initialization() {
        let config = ProviderConfig::Voyage(VoyageConfig {
            api_key: "test_key".to_string(),
            model: "voyage-2".to_string(),
            base_url: None,
        });

        let backend = VoyageProvider::new(config);
        assert!(backend.is_ok());

        let backend = backend.unwrap();
        assert_eq!(backend.dimension(), 1024);
    }

    #[test]
    fn test_voyage_dimension_mapping() {
        assert_eq!(VoyageProvider::determine_dimension("voyage-2"), 1024);
        assert_eq!(VoyageProvider::determine_dimension("voyage-code-2"), 1536);
        assert_eq!(
            VoyageProvider::determine_dimension("voyage-lite-02-instruct"),
            1024
        );
        assert_eq!(VoyageProvider::determine_dimension("unknown"), 1024);
    }

    #[test]
    fn test_voyage_info() {
        let config = ProviderConfig::Voyage(VoyageConfig {
            api_key: "test_key".to_string(),
            model: "voyage-code-2".to_string(),
            base_url: None,
        });

        let backend = VoyageProvider::new(config).unwrap();
        let info = backend.info();

        assert_eq!(info.name, "Voyage AI");
        assert_eq!(info.model, "voyage-code-2");
        assert_eq!(info.dimension, 1536);
    }

    #[test]
    fn test_voyage_custom_base_url() {
        let config = ProviderConfig::Voyage(VoyageConfig {
            api_key: "test_key".to_string(),
            model: "voyage-2".to_string(),
            base_url: Some("https://custom.example.com/v1".to_string()),
        });

        let backend = VoyageProvider::new(config).unwrap();
        assert_eq!(backend.base_url, "https://custom.example.com/v1");
    }

    #[test]
    fn test_invalid_config_type() {
        let config = ProviderConfig::FastEmbed(crate::embeddings::FastEmbedConfig {
            model: crate::embeddings::FastEmbedModel::BGESmallENV15,
            show_download_progress: false,
            cache_dir: None,
        });

        let result = VoyageProvider::new(config);
        assert!(result.is_err());
    }
}
