//! Vector database backends for storing and searching embeddings.
//!
//! This module provides a unified interface for vector databases:
//! - **SQLite** - Local SQLite database with sqlite-vec extension

#[cfg(feature = "sqlite")]
mod migrations;
#[cfg(feature = "sqlite")]
mod sqlite;
mod types;

use color_eyre::Result;

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteBackend;
pub use types::{
    ConditionType, Distance, Filter, FilterCondition, Payload, Point, Query, SearchResult,
};

/// Trait defining backend operations for vector databases.
/// This allows swapping between SQLite, Qdrant, or other backends.
pub trait VectorDB {
    /// Reset the database: drop all collections/tables and reinitialize the schema.
    /// Used for version incompatibility scenarios or complete cleanup.
    fn reset(&mut self) -> Result<()>;

    /// Create a new collection with specified dimension and distance metric.
    fn create_collection(
        &mut self,
        name: &str,
        dimension: usize,
        distance: Distance,
    ) -> Result<()>;

    /// Delete a collection.
    fn delete_collection(&mut self, name: &str) -> Result<bool>;

    /// List all collections.
    fn list_collections(&self) -> Result<Vec<String>>;

    /// Check if a collection exists.
    fn collection_exists(&self, name: &str) -> Result<bool>;

    /// Get collection info (dimension, distance metric, point count).
    fn collection_info(&self, name: &str) -> Result<Option<CollectionInfo>>;

    /// Upsert (insert or update) a single point into a collection.
    fn upsert_point(&mut self, collection: &str, point: Point) -> Result<()>;

    /// Upsert multiple points into a collection.
    fn upsert_points(&mut self, collection: &str, points: Vec<Point>) -> Result<()> {
        for point in points {
            self.upsert_point(collection, point)?;
        }
        Ok(())
    }

    /// Search for similar vectors in a collection.
    fn search(&self, collection: &str, query: &Query) -> Result<Vec<SearchResult>>;

    /// Get a point by ID from a collection.
    fn get_point(&self, collection: &str, id: &str) -> Result<Option<Point>>;

    /// Delete a point by ID from a collection.
    fn delete_point(&mut self, collection: &str, id: &str) -> Result<bool>;

    /// Count points in a collection.
    fn count_points(&self, collection: &str) -> Result<usize>;

    /// List all point IDs in a collection.
    fn list_point_ids(&self, collection: &str) -> Result<Vec<String>>;

    /// Clear all points from a collection (but keep the collection).
    fn clear_collection(&mut self, collection: &str) -> Result<()>;

    /// Set the needs_reindex flag for a collection.
    fn set_needs_reindex(&mut self, name: &str, needs_reindex: bool) -> Result<()>;

    /// Update the embedding config hash for a collection.
    fn update_config_hash(&mut self, name: &str, hash: &str) -> Result<()>;

    /// Mark a collection as successfully re-indexed.
    fn mark_reindexed(&mut self, name: &str, config_hash: &str) -> Result<()>;
}

/// Information about a collection.
#[derive(Debug, Clone)]
pub struct CollectionInfo {
    pub name: String,
    pub dimension: usize,
    pub distance: Distance,
    pub points_count: usize,
    pub embedding_config_hash: String,
    pub needs_reindex: bool,
    pub last_reindex_at: Option<i64>,
    pub content_type: String,
    pub created_at: Option<i64>,
    pub updated_at: Option<i64>,
}

/// Generic collection handle that works with any backend.
#[derive(Debug)]
pub struct Collection<B: VectorDB> {
    backend: B,
    name: String,
}

impl<B: VectorDB> Collection<B> {
    /// Create a new collection handle with an existing backend.
    pub fn new(backend: B, name: String) -> Self {
        Self { backend, name }
    }

    /// Create a new collection in the backend.
    pub fn create(&mut self, dimension: usize, distance: Distance) -> Result<()> {
        self.backend
            .create_collection(&self.name, dimension, distance)
    }

    /// Upsert a point into this collection.
    pub fn upsert_point(&mut self, point: Point) -> Result<()> {
        self.backend.upsert_point(&self.name, point)
    }

    /// Upsert multiple points into this collection.
    pub fn upsert_points(&mut self, points: Vec<Point>) -> Result<()> {
        self.backend.upsert_points(&self.name, points)
    }

    /// Search for similar vectors.
    pub fn search(&self, query: &Query) -> Result<Vec<SearchResult>> {
        self.backend.search(&self.name, query)
    }

    /// Get a point by ID.
    pub fn get_point(&self, id: &str) -> Result<Option<Point>> {
        self.backend.get_point(&self.name, id)
    }

    /// Delete a point by ID.
    pub fn delete_point(&mut self, id: &str) -> Result<bool> {
        self.backend.delete_point(&self.name, id)
    }

    /// Count points in this collection.
    pub fn count(&self) -> Result<usize> {
        self.backend.count_points(&self.name)
    }

    /// Clear all points from this collection.
    pub fn clear(&mut self) -> Result<()> {
        self.backend.clear_collection(&self.name)
    }

    /// Get collection info.
    pub fn info(&self) -> Result<Option<CollectionInfo>> {
        self.backend.collection_info(&self.name)
    }

    /// Delete this collection.
    pub fn delete(mut self) -> Result<bool> {
        self.backend.delete_collection(&self.name)
    }
}
