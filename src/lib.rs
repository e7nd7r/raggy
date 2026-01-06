//! # Raggy
//!
//! A Rust library for embeddings and vector search.
//!
//! ## Features
//!
//! - **Embeddings**: Generate text embeddings using multiple providers
//!   - FastEmbed (local, offline)
//!   - Ollama (self-hosted)
//!   - Voyage AI (cloud)
//!
//! - **Vector Database**: Store and search vectors
//!   - SQLite backend with sqlite-vec
//!   - Trait-based design for custom backends
//!
//! ## Example
//!
//! ```rust,ignore
//! use raggy::embeddings::{Embedder, FastEmbedProvider, FastEmbedConfig, FastEmbedModel, ProviderConfig};
//! use raggy::vectordb::{SqliteBackend, VectorDB, Point, Query, Distance};
//! use raggy::EmbeddingProvider;
//!
//! // Create embedder
//! let config = ProviderConfig::FastEmbed(FastEmbedConfig {
//!     model: FastEmbedModel::BGESmallENV15,
//!     show_download_progress: true,
//!     cache_dir: None,
//! });
//! let provider = FastEmbedProvider::new(config)?;
//! let embedder = Embedder::new(provider);
//!
//! // Create vector database
//! let mut db = SqliteBackend::open("vectors.db")?;
//! db.create_collection("documents", embedder.dimension(), Distance::Cosine)?;
//!
//! // Index a document
//! let vector = embedder.embed("Hello, world!")?;
//! db.upsert_point("documents", Point::new("doc1", vector))?;
//!
//! // Search
//! let query_vector = embedder.embed("greeting")?;
//! let results = db.search("documents", &Query::new(query_vector, 10))?;
//! ```

pub mod embeddings;
pub mod vectordb;

pub use embeddings::{Embedder, EmbeddingProvider};
pub use vectordb::{Distance, Filter, Point, Query, SearchResult, VectorDB};

#[cfg(feature = "sqlite")]
pub use vectordb::SqliteBackend;

#[cfg(feature = "fastembed")]
pub use embeddings::FastEmbedProvider;

#[cfg(feature = "ollama")]
pub use embeddings::OllamaProvider;

#[cfg(feature = "voyage")]
pub use embeddings::VoyageProvider;
