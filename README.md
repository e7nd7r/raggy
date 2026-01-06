# Raggy 🧵

A Rust library for embeddings and vector search.

## Features

- **Embeddings**: Generate text embeddings using multiple providers
  - FastEmbed (local, offline ONNX models)
  - Ollama (self-hosted)
  - Voyage AI (cloud)

- **Vector Database**: Store and search vectors
  - SQLite backend with sqlite-vec
  - Trait-based design for custom backends

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
raggy = { git = "https://github.com/e7nd7r/raggy" }
```

### Feature Flags

- `sqlite` (default) - SQLite vector database backend
- `fastembed` (default) - Local ONNX-based embeddings
- `ollama` - Ollama embedding provider
- `voyage` - Voyage AI embedding provider

## Quick Start

```rust
use raggy::embeddings::{Embedder, FastEmbedProvider, FastEmbedConfig, FastEmbedModel, ProviderConfig};
use raggy::vectordb::{SqliteBackend, VectorDB, Point, Query, Distance};
use raggy::EmbeddingProvider;

fn main() -> color_eyre::Result<()> {
    // Create embedder with FastEmbed (local, offline)
    let config = ProviderConfig::FastEmbed(FastEmbedConfig {
        model: FastEmbedModel::BGESmallENV15,
        show_download_progress: true,
        cache_dir: None,
    });
    let provider = FastEmbedProvider::new(config)?;
    let embedder = Embedder::new(provider);

    // Create vector database
    let mut db = SqliteBackend::open("vectors.db")?;
    db.create_collection("documents", embedder.dimension(), Distance::Cosine)?;

    // Index a document
    let vector = embedder.embed("Hello, world!")?;
    db.upsert_point("documents", Point::new("doc1", vector))?;

    // Search
    let query_vector = embedder.embed("greeting")?;
    let results = db.search("documents", &Query::new(query_vector, 10))?;

    for result in results {
        println!("Found: {} (score: {:.3})", result.point.id, result.score);
    }

    Ok(())
}
```

## Embedding Providers

### FastEmbed (Local)

```rust
use raggy::embeddings::{FastEmbedConfig, FastEmbedModel, ProviderConfig};

let config = ProviderConfig::FastEmbed(FastEmbedConfig {
    model: FastEmbedModel::BGESmallENV15,
    show_download_progress: true,
    cache_dir: None,
});
```

Available models:
- `BGESmallENV15` (384 dimensions)
- `BGEBaseENV15` (768 dimensions)
- `BGELargeENV15` (1024 dimensions)
- `AllMiniLML6V2` (384 dimensions)
- `NomicEmbedTextV1` (768 dimensions)
- And more...

### Ollama (Self-hosted)

```rust
use raggy::embeddings::{OllamaConfig, ProviderConfig};
use std::time::Duration;

let config = ProviderConfig::Ollama(OllamaConfig {
    base_url: "http://localhost:11434".to_string(),
    model: "nomic-embed-text".to_string(),
    timeout: Duration::from_secs(30),
});
```

### Voyage AI (Cloud)

```rust
use raggy::embeddings::{VoyageConfig, ProviderConfig};

let config = ProviderConfig::Voyage(VoyageConfig {
    api_key: "your-api-key".to_string(),
    model: "voyage-2".to_string(),
    base_url: None,
});
```

## Vector Database

### SQLite Backend

```rust
use raggy::vectordb::{SqliteBackend, VectorDB, Distance, Point, Query};

// Open or create database
let mut db = SqliteBackend::open("vectors.db")?;

// Create collection
db.create_collection("my_collection", 384, Distance::Cosine)?;

// Insert points
let point = Point::with_payload(
    "id1",
    vec![0.1, 0.2, ...],
    serde_json::json!({"title": "Document 1"}),
);
db.upsert_point("my_collection", point)?;

// Search
let query = Query::new(query_vector, 10)
    .with_score_threshold(0.7);
let results = db.search("my_collection", &query)?;
```

### Filtering

```rust
use raggy::vectordb::{Filter, FilterCondition, ConditionType};

let filter = Filter::new()
    .must(FilterCondition::new("category", ConditionType::Eq(json!("tech"))))
    .must_not(FilterCondition::new("status", ConditionType::Eq(json!("archived"))));

let query = Query::new(vector, 10).with_filter(filter);
```

## License

MIT
