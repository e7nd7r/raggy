//! SQLite backend using sqlite-vec extension.

use color_eyre::Result;
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection, OptionalExtension};

use super::migrations::{self, CollectionMetadata};
use super::types::{ConditionType, Distance, Filter, Point, Query, SearchResult};
use super::{CollectionInfo, VectorDB};

/// SQLite-based vector database backend using sqlite-vec extension.
pub struct SqliteBackend {
    conn: Connection,
}

impl SqliteBackend {
    /// Create a new SQLite backend connection.
    pub fn new(path: &str) -> Result<Self> {
        // Register sqlite-vec as an auto-loaded extension
        // Use c_char for cross-platform compatibility (i8 on x86_64 Linux, u8 on ARM64)
        unsafe {
            sqlite3_auto_extension(Some(std::mem::transmute::<
                *const (),
                unsafe extern "C" fn(
                    *mut rusqlite::ffi::sqlite3,
                    *mut *mut std::os::raw::c_char,
                    *const rusqlite::ffi::sqlite3_api_routines,
                ) -> std::os::raw::c_int,
            >(
                sqlite_vec::sqlite3_vec_init as *const ()
            )));
        }

        let conn = if path == ":memory:" {
            Connection::open_in_memory()?
        } else {
            Connection::open(path)?
        };

        let mut backend = Self { conn };
        backend.initialize_metadata_table()?;
        Ok(backend)
    }

    /// Open an existing database (alias for new).
    pub fn open(path: &str) -> Result<Self> {
        Self::new(path)
    }
}

impl VectorDB for SqliteBackend {
    fn reset(&mut self) -> Result<()> {
        // Get all collection names from metadata
        let collections = self.list_collections()?;

        // Drop each collection's tables
        for name in collections {
            let table_name = format!("{}_vectors", sanitize_name(&name));
            let payload_table = format!("{}_payload", sanitize_name(&name));

            // Drop tables if they exist
            self.conn
                .execute(&format!("DROP TABLE IF EXISTS {}", payload_table), [])?;
            self.conn
                .execute(&format!("DROP TABLE IF EXISTS {}", table_name), [])?;
        }

        // Drop metadata table
        self.conn
            .execute("DROP TABLE IF EXISTS _collection_metadata", [])?;

        // Reinitialize the schema
        self.initialize_metadata_table()
    }

    fn create_collection(
        &mut self,
        name: &str,
        dimension: usize,
        distance: Distance,
    ) -> Result<()> {
        // Check if collection already exists
        if self.collection_exists(name)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' already exists",
                name
            ));
        }

        // Create the vector table using vec0 virtual table
        let table_name = format!("{}_vectors", sanitize_name(name));
        self.conn.execute(
            &format!(
                "CREATE VIRTUAL TABLE {} USING vec0(
                    id TEXT PRIMARY KEY,
                    embedding float[{}]
                )",
                table_name, dimension
            ),
            [],
        )?;

        // Create the payload table
        let payload_table = format!("{}_payload", sanitize_name(name));
        self.conn.execute(
            &format!(
                "CREATE TABLE {} (
                    id TEXT PRIMARY KEY,
                    payload TEXT
                )",
                payload_table
            ),
            [],
        )?;

        // Store collection metadata
        self.conn.execute(
            "INSERT INTO __collections (name, dimension, distance) VALUES (?1, ?2, ?3)",
            params![name, dimension as i64, distance_to_string(distance)],
        )?;

        Ok(())
    }

    fn delete_collection(&mut self, name: &str) -> Result<bool> {
        if !self.collection_exists(name)? {
            return Ok(false);
        }

        let table_name = format!("{}_vectors", sanitize_name(name));
        let payload_table = format!("{}_payload", sanitize_name(name));

        // Drop both tables
        self.conn
            .execute(&format!("DROP TABLE IF EXISTS {}", table_name), [])?;
        self.conn
            .execute(&format!("DROP TABLE IF EXISTS {}", payload_table), [])?;

        // Remove from metadata
        self.conn
            .execute("DELETE FROM __collections WHERE name = ?1", params![name])?;

        Ok(true)
    }

    fn list_collections(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT name FROM __collections")?;
        let collections = stmt
            .query_map([], |row| row.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(collections)
    }

    fn collection_exists(&self, name: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM __collections WHERE name = ?1",
            params![name],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    fn collection_info(&self, name: &str) -> Result<Option<CollectionInfo>> {
        let result = self
            .conn
            .query_row(
                "SELECT name, dimension, distance, embedding_config_hash, needs_reindex,
                        last_reindex_at, content_type, created_at, updated_at
                 FROM __collections WHERE name = ?1",
                params![name],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, bool>(4)?,
                        row.get::<_, Option<i64>>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, Option<i64>>(7)?,
                        row.get::<_, Option<i64>>(8)?,
                    ))
                },
            )
            .optional()?;

        if let Some((
            coll_name,
            dimension,
            distance_str,
            hash,
            needs_reindex,
            last_reindex_at,
            content_type,
            created_at,
            updated_at,
        )) = result
        {
            let table_name = format!("{}_vectors", sanitize_name(&coll_name));
            let count: i64 = self.conn.query_row(
                &format!("SELECT COUNT(*) FROM {}", table_name),
                [],
                |row| row.get(0),
            )?;

            Ok(Some(CollectionInfo {
                name: coll_name,
                dimension: dimension as usize,
                distance: string_to_distance(&distance_str),
                points_count: count as usize,
                embedding_config_hash: hash,
                needs_reindex,
                last_reindex_at,
                content_type,
                created_at,
                updated_at,
            }))
        } else {
            Ok(None)
        }
    }

    fn upsert_point(&mut self, collection: &str, point: Point) -> Result<()> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        // Get collection info to validate dimension
        let info = self.collection_info(collection)?.unwrap();
        if point.vector.len() != info.dimension {
            return Err(color_eyre::eyre::eyre!(
                "Vector dimension {} does not match collection dimension {}",
                point.vector.len(),
                info.dimension
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let payload_table = format!("{}_payload", sanitize_name(collection));

        // Convert vector to bytes for sqlite-vec
        let vector_bytes = vector_to_bytes(&point.vector);

        // sqlite-vec's vec0 virtual table doesn't support INSERT OR REPLACE
        // So we need to delete first, then insert (this is an upsert operation)
        // Use a transaction to ensure atomicity

        let tx = self.conn.transaction()?;

        // Delete existing point if it exists (for both vector and payload tables)
        tx.execute(
            &format!("DELETE FROM {} WHERE id = ?1", table_name),
            params![point.id],
        )?;
        tx.execute(
            &format!("DELETE FROM {} WHERE id = ?1", payload_table),
            params![point.id],
        )?;

        // Insert vector
        tx.execute(
            &format!("INSERT INTO {} (id, embedding) VALUES (?1, ?2)", table_name),
            params![point.id, vector_bytes],
        )?;

        // Insert payload if present
        if let Some(payload) = point.payload {
            let payload_json = serde_json::to_string(&payload)?;
            tx.execute(
                &format!(
                    "INSERT INTO {} (id, payload) VALUES (?1, ?2)",
                    payload_table
                ),
                params![point.id, payload_json],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    fn search(&self, collection: &str, query: &Query) -> Result<Vec<SearchResult>> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let info = self.collection_info(collection)?.unwrap();
        let table_name = format!("{}_vectors", sanitize_name(collection));
        let payload_table = format!("{}_payload", sanitize_name(collection));

        // Determine if this is a vector search or filter-only query
        let is_vector_search = query.vector.is_some();
        let query_bytes = query.vector.as_ref().map(|v| vector_to_bytes(v));

        if let Some(ref qv) = query.vector {
            if qv.len() != info.dimension {
                return Err(color_eyre::eyre::eyre!(
                    "Query dimension {} does not match collection dimension {}",
                    qv.len(),
                    info.dimension
                ));
            }
        }

        // Build WHERE clause - param offset depends on whether we have a vector and limit
        // Vector search: ?1 = query bytes, ?2 = limit (if any), then filters
        // Non-vector: ?1 = limit (if any), then filters
        let param_offset = match (is_vector_search, query.limit.is_some()) {
            (true, true) => 3,   // vector at ?1, limit at ?2, filter starts at ?3
            (true, false) => 2,  // vector at ?1, filter starts at ?2
            (false, true) => 2,  // limit at ?1, filter starts at ?2
            (false, false) => 1, // no initial params, filter starts at ?1
        };
        let (where_clause, filter_params) = if let Some(filter) = &query.filter {
            build_filter_clause(filter, param_offset)
        } else {
            ("1=1".to_string(), Vec::new())
        };

        // Build SQL and parameters based on query type
        let (sql, mut all_params): (String, Vec<Box<dyn rusqlite::ToSql>>) = if is_vector_search {
            let distance_fn = info.distance.to_sql_function();
            let limit_clause = if query.limit.is_some() {
                "LIMIT ?2"
            } else {
                ""
            };
            let sql = format!(
                "SELECT v.id, v.embedding, p.payload, {}(v.embedding, ?1) as distance
                 FROM {} v
                 LEFT JOIN {} p ON v.id = p.id
                 WHERE {}
                 ORDER BY distance ASC
                 {}",
                distance_fn, table_name, payload_table, where_clause, limit_clause
            );
            let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(query_bytes.unwrap())];
            if let Some(limit) = query.limit {
                params.push(Box::new(limit));
            }
            (sql, params)
        } else {
            let limit_clause = if query.limit.is_some() {
                "LIMIT ?1"
            } else {
                ""
            };
            let sql = format!(
                "SELECT v.id, v.embedding, p.payload
                 FROM {} v
                 LEFT JOIN {} p ON v.id = p.id
                 WHERE {}
                 {}",
                table_name, payload_table, where_clause, limit_clause
            );
            let params: Vec<Box<dyn rusqlite::ToSql>> = if let Some(limit) = query.limit {
                vec![Box::new(limit)]
            } else {
                vec![]
            };
            (sql, params)
        };

        // Add filter parameters
        for param in filter_params {
            all_params.push(json_value_to_sql_param(param));
        }

        let param_refs: Vec<&dyn rusqlite::ToSql> = all_params.iter().map(|p| p.as_ref()).collect();
        let mut stmt = self.conn.prepare(&sql)?;

        let results: Vec<SearchResult> = if is_vector_search {
            stmt.query_map(param_refs.as_slice(), |row| {
                let id: String = row.get(0)?;
                let embedding_bytes: Vec<u8> = row.get(1)?;
                let payload_json: Option<String> = row.get(2)?;
                let distance: f32 = row.get(3)?;

                let point = Point {
                    id,
                    vector: bytes_to_vector(&embedding_bytes),
                    payload: parse_payload_json(payload_json)?,
                };
                let score = distance_to_score(distance, info.distance);
                Ok(SearchResult { point, score })
            })?
            .collect::<Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(param_refs.as_slice(), |row| {
                let id: String = row.get(0)?;
                let embedding_bytes: Vec<u8> = row.get(1)?;
                let payload_json: Option<String> = row.get(2)?;

                let point = Point {
                    id,
                    vector: bytes_to_vector(&embedding_bytes),
                    payload: parse_payload_json(payload_json)?,
                };
                Ok(SearchResult { point, score: 1.0 })
            })?
            .collect::<Result<Vec<_>, _>>()?
        };

        // Apply score threshold if provided (only meaningful for vector search)
        if is_vector_search {
            if let Some(threshold) = query.score_threshold {
                return Ok(results
                    .into_iter()
                    .filter(|r| r.score >= threshold)
                    .collect());
            }
        }

        Ok(results)
    }

    fn get_point(&self, collection: &str, id: &str) -> Result<Option<Point>> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let payload_table = format!("{}_payload", sanitize_name(collection));

        let result = self
            .conn
            .query_row(
                &format!(
                    "SELECT v.id, v.embedding, p.payload
                     FROM {} v
                     LEFT JOIN {} p ON v.id = p.id
                     WHERE v.id = ?1",
                    table_name, payload_table
                ),
                params![id],
                |row| {
                    let id: String = row.get(0)?;
                    let embedding_bytes: Vec<u8> = row.get(1)?;
                    let payload_json: Option<String> = row.get(2)?;

                    let vector = bytes_to_vector(&embedding_bytes);
                    let payload = payload_json
                        .map(|json| serde_json::from_str(&json))
                        .transpose()
                        .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;

                    Ok(Point {
                        id,
                        vector,
                        payload,
                    })
                },
            )
            .optional()?;

        Ok(result)
    }

    fn delete_point(&mut self, collection: &str, id: &str) -> Result<bool> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let payload_table = format!("{}_payload", sanitize_name(collection));

        let affected = self.conn.execute(
            &format!("DELETE FROM {} WHERE id = ?1", table_name),
            params![id],
        )?;

        // Also delete from payload table
        self.conn.execute(
            &format!("DELETE FROM {} WHERE id = ?1", payload_table),
            params![id],
        )?;

        Ok(affected > 0)
    }

    fn count_points(&self, collection: &str) -> Result<usize> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let count: i64 =
            self.conn
                .query_row(&format!("SELECT COUNT(*) FROM {}", table_name), [], |row| {
                    row.get(0)
                })?;

        Ok(count as usize)
    }

    fn list_point_ids(&self, collection: &str) -> Result<Vec<String>> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let mut stmt = self
            .conn
            .prepare(&format!("SELECT id FROM {}", table_name))?;

        let ids: Vec<String> = stmt
            .query_map([], |row| row.get(0))?
            .filter_map(|r| r.ok())
            .collect();

        Ok(ids)
    }

    fn clear_collection(&mut self, collection: &str) -> Result<()> {
        if !self.collection_exists(collection)? {
            return Err(color_eyre::eyre::eyre!(
                "Collection '{}' does not exist",
                collection
            ));
        }

        let table_name = format!("{}_vectors", sanitize_name(collection));
        let payload_table = format!("{}_payload", sanitize_name(collection));

        self.conn
            .execute(&format!("DELETE FROM {}", table_name), [])?;
        self.conn
            .execute(&format!("DELETE FROM {}", payload_table), [])?;

        Ok(())
    }

    fn set_needs_reindex(&mut self, name: &str, needs_reindex: bool) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        self.conn.execute(
            "UPDATE __collections SET needs_reindex = ?1, updated_at = ?2 WHERE name = ?3",
            params![needs_reindex, now, name],
        )?;

        Ok(())
    }

    fn update_config_hash(&mut self, name: &str, hash: &str) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        self.conn.execute(
            "UPDATE __collections SET embedding_config_hash = ?1, updated_at = ?2 WHERE name = ?3",
            params![hash, now, name],
        )?;

        Ok(())
    }

    fn mark_reindexed(&mut self, name: &str, config_hash: &str) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        self.conn.execute(
            "UPDATE __collections
             SET needs_reindex = ?1,
                 embedding_config_hash = ?2,
                 last_reindex_at = ?3,
                 updated_at = ?3
             WHERE name = ?4",
            params![false, config_hash, now, name],
        )?;

        Ok(())
    }
}

impl SqliteBackend {
    /// Initialize the metadata table for tracking collections.
    fn initialize_metadata_table(&mut self) -> Result<()> {
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS __collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                distance TEXT NOT NULL
            )",
            [],
        )?;

        // Run all migrations
        migrations::run_migrations(&self.conn)?;

        Ok(())
    }

    /// Get collection metadata.
    pub fn get_collection_metadata(&self, name: &str) -> Result<Option<CollectionMetadata>> {
        let result = self.conn.query_row(
            "SELECT embedding_config_hash, needs_reindex, last_reindex_at, content_type, created_at, updated_at
             FROM __collections WHERE name = ?1",
            params![name],
            |row| {
                Ok(CollectionMetadata {
                    embedding_config_hash: row.get(0)?,
                    needs_reindex: row.get(1)?,
                    last_reindex_at: row.get(2)?,
                    content_type: row.get(3)?,
                    created_at: row.get(4)?,
                    updated_at: row.get(5)?,
                })
            },
        ).optional()?;

        Ok(result)
    }

    /// Update collection metadata.
    pub fn update_collection_metadata(
        &mut self,
        name: &str,
        metadata: &CollectionMetadata,
    ) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        self.conn.execute(
            "UPDATE __collections
             SET embedding_config_hash = ?1,
                 needs_reindex = ?2,
                 last_reindex_at = ?3,
                 content_type = ?4,
                 updated_at = ?5
             WHERE name = ?6",
            params![
                metadata.embedding_config_hash,
                metadata.needs_reindex,
                metadata.last_reindex_at,
                metadata.content_type,
                now,
                name
            ],
        )?;

        Ok(())
    }
}

// Helper functions

/// Build SQL WHERE clause from filter conditions.
/// Returns (where_clause, params).
/// Placeholder numbers start at the given offset.
fn build_filter_clause(filter: &Filter, param_offset: usize) -> (String, Vec<serde_json::Value>) {
    let mut conditions = Vec::new();
    let mut params = Vec::new();
    let mut current_param = param_offset;

    // Process MUST conditions (all must be true - AND)
    if !filter.must.is_empty() {
        let mut must_conditions = Vec::new();
        for condition in &filter.must {
            let (clause, values) =
                build_condition_clause(&condition.field, &condition.condition_type, current_param);
            current_param += values.len();
            must_conditions.push(clause);
            params.extend(values);
        }
        if !must_conditions.is_empty() {
            conditions.push(format!("({})", must_conditions.join(" AND ")));
        }
    }

    // Process SHOULD conditions (at least one must be true - OR)
    if !filter.should.is_empty() {
        let mut should_conditions = Vec::new();
        for condition in &filter.should {
            let (clause, values) =
                build_condition_clause(&condition.field, &condition.condition_type, current_param);
            current_param += values.len();
            should_conditions.push(clause);
            params.extend(values);
        }
        if !should_conditions.is_empty() {
            conditions.push(format!("({})", should_conditions.join(" OR ")));
        }
    }

    // Process MUST_NOT conditions (none must be true - NOT)
    if !filter.must_not.is_empty() {
        let mut must_not_conditions = Vec::new();
        for condition in &filter.must_not {
            let (clause, values) =
                build_condition_clause(&condition.field, &condition.condition_type, current_param);
            current_param += values.len();
            must_not_conditions.push(format!("NOT ({})", clause));
            params.extend(values);
        }
        if !must_not_conditions.is_empty() {
            conditions.push(format!("({})", must_not_conditions.join(" AND ")));
        }
    }

    if conditions.is_empty() {
        ("1=1".to_string(), params)
    } else {
        (conditions.join(" AND "), params)
    }
}

/// Build a single condition clause for a field and condition type.
/// Uses SQLite's json_extract function to query JSON payload.
/// param_num is the starting parameter number for placeholders.
fn build_condition_clause(
    field: &str,
    condition_type: &ConditionType,
    param_num: usize,
) -> (String, Vec<serde_json::Value>) {
    let json_path = format!("$.{}", field);

    match condition_type {
        ConditionType::Eq(value) => (
            format!("json_extract(p.payload, '{}') = ?{}", json_path, param_num),
            vec![value.clone()],
        ),
        ConditionType::Ne(value) => (
            format!("json_extract(p.payload, '{}') != ?{}", json_path, param_num),
            vec![value.clone()],
        ),
        ConditionType::Gt(value) => (
            format!(
                "CAST(json_extract(p.payload, '{}') AS REAL) > ?{}",
                json_path, param_num
            ),
            vec![value.clone()],
        ),
        ConditionType::Gte(value) => (
            format!(
                "CAST(json_extract(p.payload, '{}') AS REAL) >= ?{}",
                json_path, param_num
            ),
            vec![value.clone()],
        ),
        ConditionType::Lt(value) => (
            format!(
                "CAST(json_extract(p.payload, '{}') AS REAL) < ?{}",
                json_path, param_num
            ),
            vec![value.clone()],
        ),
        ConditionType::Lte(value) => (
            format!(
                "CAST(json_extract(p.payload, '{}') AS REAL) <= ?{}",
                json_path, param_num
            ),
            vec![value.clone()],
        ),
        ConditionType::In(values) => {
            let placeholders = (param_num..param_num + values.len())
                .map(|i| format!("?{}", i))
                .collect::<Vec<_>>()
                .join(", ");
            (
                format!(
                    "json_extract(p.payload, '{}') IN ({})",
                    json_path, placeholders
                ),
                values.clone(),
            )
        }
        ConditionType::NotIn(values) => {
            let placeholders = (param_num..param_num + values.len())
                .map(|i| format!("?{}", i))
                .collect::<Vec<_>>()
                .join(", ");
            (
                format!(
                    "json_extract(p.payload, '{}') NOT IN ({})",
                    json_path, placeholders
                ),
                values.clone(),
            )
        }
    }
}

/// Sanitize collection name to be safe for SQL table names.
fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Convert Distance enum to string for storage.
fn distance_to_string(distance: Distance) -> &'static str {
    match distance {
        Distance::Cosine => "cosine",
        Distance::Euclidean => "euclidean",
        Distance::Dot => "dot",
    }
}

/// Convert string to Distance enum.
fn string_to_distance(s: &str) -> Distance {
    match s {
        "cosine" => Distance::Cosine,
        "euclidean" => Distance::Euclidean,
        "dot" => Distance::Dot,
        _ => Distance::Cosine, // Default
    }
}

/// Convert sqlite-vec distance to similarity score [0, 1] where 1 is most similar.
/// sqlite-vec functions return raw distance values.
fn distance_to_score(distance: f32, metric: Distance) -> f32 {
    match metric {
        Distance::Cosine => {
            // vec_distance_cosine returns distance in [0, 2]
            // Convert to similarity: 0 distance = 1.0 score, 2 distance = 0.0 score
            1.0 - (distance / 2.0).clamp(0.0, 1.0)
        }
        Distance::Euclidean => {
            // vec_distance_L2 returns Euclidean distance [0, inf)
            // Use inverse: closer = higher score
            1.0 / (1.0 + distance)
        }
        Distance::Dot => {
            // vec_distance_dot returns dot product distance
            // For normalized vectors, dot product is in [-1, 1]
            // Distance is typically (1 - dot_product) or similar
            // Assuming distance is [0, 2], convert to score
            1.0 - (distance / 2.0).clamp(0.0, 1.0)
        }
    }
}

/// Convert a vector of f32 to bytes for sqlite-vec.
/// sqlite-vec expects float32 data as raw bytes.
fn vector_to_bytes(vector: &[f32]) -> Vec<u8> {
    vector
        .iter()
        .flat_map(|&f| f.to_le_bytes())
        .collect::<Vec<u8>>()
}

/// Convert bytes back to a vector of f32.
fn bytes_to_vector(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Convert JSON value to SQL parameter.
fn json_value_to_sql_param(value: serde_json::Value) -> Box<dyn rusqlite::ToSql> {
    match value {
        serde_json::Value::String(s) => Box::new(s),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Box::new(i)
            } else if let Some(f) = n.as_f64() {
                Box::new(f)
            } else {
                Box::new(n.to_string())
            }
        }
        serde_json::Value::Bool(b) => Box::new(b),
        serde_json::Value::Null => Box::new(rusqlite::types::Null),
        _ => Box::new(value.to_string()),
    }
}

/// Parse optional payload JSON string.
fn parse_payload_json(
    payload_json: Option<String>,
) -> Result<Option<serde_json::Value>, rusqlite::Error> {
    payload_json
        .map(|json| serde_json::from_str(&json))
        .transpose()
        .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_new_backend() {
        let backend = SqliteBackend::new(":memory:");
        assert!(backend.is_ok());
    }

    #[test]
    fn test_create_and_list_collections() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test_collection", 128, Distance::Cosine)
            .unwrap();

        let collections = backend.list_collections().unwrap();
        assert_eq!(collections.len(), 1);
        assert_eq!(collections[0], "test_collection");
    }

    #[test]
    fn test_collection_exists() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        assert!(!backend.collection_exists("test").unwrap());

        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        assert!(backend.collection_exists("test").unwrap());
    }

    #[test]
    fn test_upsert_and_get_point() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        let point = Point::with_payload(
            "1",
            vec![0.1, 0.2, 0.3],
            json!({"name": "test", "value": 42}),
        );

        backend.upsert_point("test", point.clone()).unwrap();

        let retrieved = backend.get_point("test", "1").unwrap();
        assert!(retrieved.is_some());

        let retrieved = retrieved.unwrap();
        assert_eq!(retrieved.id, "1");
        assert_eq!(retrieved.vector, vec![0.1, 0.2, 0.3]);
        assert_eq!(retrieved.payload.unwrap()["name"], "test");
    }

    #[test]
    fn test_search() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        // Insert test points
        backend
            .upsert_point("test", Point::new("1", vec![1.0, 0.0, 0.0]))
            .unwrap();
        backend
            .upsert_point("test", Point::new("2", vec![0.9, 0.1, 0.0]))
            .unwrap();
        backend
            .upsert_point("test", Point::new("3", vec![0.0, 1.0, 0.0]))
            .unwrap();

        // Search using Query struct
        let query = Query::new(vec![1.0, 0.0, 0.0], 2);
        let results = backend.search("test", &query).unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].point.id, "1");
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_search_with_threshold() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        // Insert test points
        backend
            .upsert_point("test", Point::new("1", vec![1.0, 0.0, 0.0]))
            .unwrap();
        backend
            .upsert_point("test", Point::new("2", vec![0.0, 1.0, 0.0]))
            .unwrap();

        // Search with high threshold - should only return exact match
        let query = Query::new(vec![1.0, 0.0, 0.0], 10).with_score_threshold(0.95);
        let results = backend.search("test", &query).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].point.id, "1");
    }

    #[test]
    fn test_delete_point() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        backend
            .upsert_point("test", Point::new("1", vec![1.0, 0.0, 0.0]))
            .unwrap();

        assert_eq!(backend.count_points("test").unwrap(), 1);

        let deleted = backend.delete_point("test", "1").unwrap();
        assert!(deleted);

        assert_eq!(backend.count_points("test").unwrap(), 0);
    }

    #[test]
    fn test_collection_info() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();

        backend
            .create_collection("test", 128, Distance::Euclidean)
            .unwrap();

        backend
            .upsert_point("test", Point::new("1", vec![0.0; 128]))
            .unwrap();

        let info = backend.collection_info("test").unwrap();
        assert!(info.is_some());

        let info = info.unwrap();
        assert_eq!(info.name, "test");
        assert_eq!(info.dimension, 128);
        assert_eq!(info.distance, Distance::Euclidean);
        assert_eq!(info.points_count, 1);
    }

    #[test]
    fn test_sanitize_name() {
        assert_eq!(sanitize_name("my-collection"), "my_collection");
        assert_eq!(sanitize_name("test.name"), "test_name");
        assert_eq!(sanitize_name("valid_name"), "valid_name");
    }

    #[test]
    fn test_vector_bytes_conversion() {
        let original = vec![1.5, 2.5, 3.5];
        let bytes = vector_to_bytes(&original);
        let converted = bytes_to_vector(&bytes);
        assert_eq!(original, converted);
    }

    #[test]
    fn test_filter_eq() {
        let mut backend = SqliteBackend::new(":memory:").unwrap();
        backend
            .create_collection("test", 3, Distance::Cosine)
            .unwrap();

        // Insert points with different cities
        backend
            .upsert_point(
                "test",
                Point::with_payload("1", vec![1.0, 0.0, 0.0], json!({"city": "Berlin"})),
            )
            .unwrap();
        backend
            .upsert_point(
                "test",
                Point::with_payload("2", vec![0.9, 0.1, 0.0], json!({"city": "London"})),
            )
            .unwrap();
        backend
            .upsert_point(
                "test",
                Point::with_payload("3", vec![0.8, 0.2, 0.0], json!({"city": "Berlin"})),
            )
            .unwrap();

        // Search with filter for city = Berlin
        let filter = Filter::new().must(FilterCondition::new(
            "city",
            ConditionType::Eq(json!("Berlin")),
        ));
        let query = Query::new(vec![1.0, 0.0, 0.0], 10).with_filter(filter);
        let results = backend.search("test", &query).unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].point.id, "1");
        assert_eq!(results[1].point.id, "3");
    }
}
