//! Types for vector database operations.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Distance metric for vector similarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Distance {
    /// Cosine similarity (most common for embeddings).
    Cosine,
    /// Euclidean distance (L2 norm).
    Euclidean,
    /// Dot product similarity.
    Dot,
}

impl Distance {
    /// Convert to SQL function name for sqlite-vec.
    pub fn to_sql_function(&self) -> &'static str {
        match self {
            Distance::Cosine => "vec_distance_cosine",
            Distance::Euclidean => "vec_distance_L2",
            Distance::Dot => "vec_distance_dot",
        }
    }
}

/// Payload is a JSON-like structure that holds metadata for a point.
/// This aligns with Qdrant's concept of payload.
pub type Payload = serde_json::Value;

/// A Point represents a vector with an ID and optional payload.
/// This aligns with Qdrant's Point concept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Point {
    /// Unique identifier for the point (can be string or number in Qdrant).
    pub id: String,
    /// The vector embeddings.
    pub vector: Vec<f32>,
    /// Optional metadata payload (JSON).
    pub payload: Option<Payload>,
}

impl Point {
    /// Create a new point with vector only.
    pub fn new(id: impl Into<String>, vector: Vec<f32>) -> Self {
        Self {
            id: id.into(),
            vector,
            payload: None,
        }
    }

    /// Create a new point with vector and payload.
    pub fn with_payload(id: impl Into<String>, vector: Vec<f32>, payload: Payload) -> Self {
        Self {
            id: id.into(),
            vector,
            payload: Some(payload),
        }
    }

    /// Create a point from key-value pairs (convenience method).
    pub fn with_kv_payload(
        id: impl Into<String>,
        vector: Vec<f32>,
        kv: HashMap<String, serde_json::Value>,
    ) -> Self {
        Self {
            id: id.into(),
            vector,
            payload: Some(serde_json::json!(kv)),
        }
    }
}

/// Search result containing a point and its similarity score.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// The matching point.
    pub point: Point,
    /// Similarity score (higher is more similar, normalized to [0, 1]).
    pub score: f32,
}

/// Filter conditions for searching points.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    /// Conditions that must all be true.
    pub must: Vec<FilterCondition>,
    /// Conditions where at least one must be true.
    pub should: Vec<FilterCondition>,
    /// Conditions that must not be true.
    pub must_not: Vec<FilterCondition>,
}

impl Filter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn must(mut self, condition: FilterCondition) -> Self {
        self.must.push(condition);
        self
    }

    pub fn should(mut self, condition: FilterCondition) -> Self {
        self.should.push(condition);
        self
    }

    pub fn must_not(mut self, condition: FilterCondition) -> Self {
        self.must_not.push(condition);
        self
    }
}

/// A single filter condition.
#[derive(Debug, Clone)]
pub struct FilterCondition {
    pub field: String,
    pub condition_type: ConditionType,
}

impl FilterCondition {
    pub fn new(field: impl Into<String>, condition_type: ConditionType) -> Self {
        Self {
            field: field.into(),
            condition_type,
        }
    }
}

/// Types of filter conditions.
#[derive(Debug, Clone)]
pub enum ConditionType {
    /// Exact match.
    Eq(serde_json::Value),
    /// Not equal.
    Ne(serde_json::Value),
    /// Greater than.
    Gt(serde_json::Value),
    /// Greater than or equal.
    Gte(serde_json::Value),
    /// Less than.
    Lt(serde_json::Value),
    /// Less than or equal.
    Lte(serde_json::Value),
    /// Value in array.
    In(Vec<serde_json::Value>),
    /// Value not in array.
    NotIn(Vec<serde_json::Value>),
}

/// A complete vector search query.
#[derive(Debug, Clone)]
pub struct Query {
    /// The query vector (optional - if None, returns all points matching filters).
    pub vector: Option<Vec<f32>>,
    /// Maximum number of results to return (None = all results).
    pub limit: Option<usize>,
    /// Optional filter for results.
    pub filter: Option<Filter>,
    /// Minimum score threshold (0.0 to 1.0, only applies when vector is provided).
    pub score_threshold: Option<f32>,
}

impl Query {
    /// Create a new query with just a vector and limit.
    pub fn new(vector: Vec<f32>, limit: usize) -> Self {
        Self {
            vector: Some(vector),
            limit: Some(limit),
            filter: None,
            score_threshold: None,
        }
    }

    /// Create a filter-only query (no vector search).
    pub fn filter_only(limit: Option<usize>) -> Self {
        Self {
            vector: None,
            limit,
            filter: None,
            score_threshold: None,
        }
    }

    /// Create a query that returns all results.
    pub fn all() -> Self {
        Self {
            vector: None,
            limit: None,
            filter: None,
            score_threshold: None,
        }
    }

    /// Set the filter.
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Set the score threshold.
    pub fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = Some(threshold);
        self
    }

    /// Set the limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_distance_sql_function() {
        assert_eq!(Distance::Cosine.to_sql_function(), "vec_distance_cosine");
        assert_eq!(Distance::Euclidean.to_sql_function(), "vec_distance_L2");
        assert_eq!(Distance::Dot.to_sql_function(), "vec_distance_dot");
    }

    #[test]
    fn test_point_creation() {
        let point = Point::new("1", vec![0.1, 0.2, 0.3]);
        assert_eq!(point.id, "1");
        assert_eq!(point.vector, vec![0.1, 0.2, 0.3]);
        assert!(point.payload.is_none());
    }

    #[test]
    fn test_point_with_payload() {
        let payload = json!({"city": "Berlin", "price": 1.99});
        let point = Point::with_payload("1", vec![0.1, 0.2, 0.3], payload.clone());

        assert_eq!(point.id, "1");
        assert_eq!(point.vector, vec![0.1, 0.2, 0.3]);
        assert_eq!(point.payload, Some(payload));
    }

    #[test]
    fn test_point_with_kv_payload() {
        let mut kv = HashMap::new();
        kv.insert("name".to_string(), json!("test"));
        kv.insert("value".to_string(), json!(42));

        let point = Point::with_kv_payload("1", vec![0.1, 0.2], kv);

        assert!(point.payload.is_some());
        let payload = point.payload.unwrap();
        assert_eq!(payload["name"], "test");
        assert_eq!(payload["value"], 42);
    }
}
