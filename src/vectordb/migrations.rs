//! Database migrations for the SQLite backend.

use color_eyre::Result;
use rusqlite::{params, Connection};

/// Metadata for a collection.
#[derive(Debug, Clone)]
pub struct CollectionMetadata {
    pub embedding_config_hash: String,
    pub needs_reindex: bool,
    pub last_reindex_at: Option<i64>,
    pub content_type: String,
    pub created_at: Option<i64>,
    pub updated_at: Option<i64>,
}

/// Run all migrations on the database.
pub fn run_migrations(conn: &Connection) -> Result<()> {
    migrate_001_add_collection_metadata(conn)?;
    Ok(())
}

/// Migration 001: Add metadata columns to __collections table.
/// Adds: embedding_config_hash, needs_reindex, last_reindex_at, content_type, created_at, updated_at
fn migrate_001_add_collection_metadata(conn: &Connection) -> Result<()> {
    // Check if migration is needed by checking for embedding_config_hash column
    let has_new_columns: bool = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('__collections') WHERE name = 'embedding_config_hash'",
        [],
        |row| {
            let count: i64 = row.get(0)?;
            Ok(count > 0)
        },
    )?;

    if !has_new_columns {
        // Add new metadata columns
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN embedding_config_hash TEXT DEFAULT ''",
            [],
        )?;
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN needs_reindex BOOLEAN DEFAULT 0",
            [],
        )?;
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN last_reindex_at INTEGER",
            [],
        )?;
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN content_type TEXT DEFAULT 'generic'",
            [],
        )?;
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN created_at INTEGER",
            [],
        )?;
        conn.execute(
            "ALTER TABLE __collections ADD COLUMN updated_at INTEGER",
            [],
        )?;

        // Create index on needs_reindex for efficient querying
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_collections_needs_reindex ON __collections(needs_reindex)",
            [],
        )?;

        // Set created_at and updated_at for existing collections to current timestamp
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        conn.execute(
            "UPDATE __collections SET created_at = ?1, updated_at = ?1 WHERE created_at IS NULL",
            params![now],
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    #[test]
    fn test_migration_001_adds_columns() {
        let conn = Connection::open_in_memory().unwrap();

        // Create the initial __collections table (old schema)
        conn.execute(
            "CREATE TABLE __collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                distance TEXT NOT NULL
            )",
            [],
        )
        .unwrap();

        // Insert a test collection
        conn.execute(
            "INSERT INTO __collections (name, dimension, distance) VALUES ('test', 128, 'cosine')",
            [],
        )
        .unwrap();

        // Run migration
        migrate_001_add_collection_metadata(&conn).unwrap();

        // Verify new columns exist
        let column_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('__collections') WHERE name IN (
                    'embedding_config_hash', 'needs_reindex', 'last_reindex_at',
                    'content_type', 'created_at', 'updated_at'
                )",
                [],
                |row| row.get(0),
            )
            .unwrap();

        assert_eq!(column_count, 6, "All 6 new columns should be added");

        // Verify default values
        let (hash, needs_reindex, content_type): (String, bool, String) = conn
            .query_row(
                "SELECT embedding_config_hash, needs_reindex, content_type FROM __collections WHERE name = 'test'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();

        assert_eq!(hash, "", "Default hash should be empty string");
        assert!(!needs_reindex, "Default needs_reindex should be false");
        assert_eq!(
            content_type, "generic",
            "Default content_type should be 'generic'"
        );

        // Verify timestamps were set
        let (created_at, updated_at): (Option<i64>, Option<i64>) = conn
            .query_row(
                "SELECT created_at, updated_at FROM __collections WHERE name = 'test'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();

        assert!(created_at.is_some(), "created_at should be set");
        assert!(updated_at.is_some(), "updated_at should be set");
    }

    #[test]
    fn test_migration_001_is_idempotent() {
        let conn = Connection::open_in_memory().unwrap();

        // Create the initial table
        conn.execute(
            "CREATE TABLE __collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                distance TEXT NOT NULL
            )",
            [],
        )
        .unwrap();

        // Run migration twice
        migrate_001_add_collection_metadata(&conn).unwrap();
        let result = migrate_001_add_collection_metadata(&conn);

        // Should not error
        assert!(result.is_ok(), "Migration should be idempotent");
    }

    #[test]
    fn test_migration_001_preserves_existing_data() {
        let conn = Connection::open_in_memory().unwrap();

        // Create the initial table and insert data
        conn.execute(
            "CREATE TABLE __collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                distance TEXT NOT NULL
            )",
            [],
        )
        .unwrap();

        conn.execute(
            "INSERT INTO __collections (name, dimension, distance) VALUES ('test1', 128, 'cosine')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO __collections (name, dimension, distance) VALUES ('test2', 256, 'euclidean')",
            [],
        )
        .unwrap();

        // Run migration
        migrate_001_add_collection_metadata(&conn).unwrap();

        // Verify original data is preserved
        let (name, dimension, distance): (String, i64, String) = conn
            .query_row(
                "SELECT name, dimension, distance FROM __collections WHERE name = 'test1'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();

        assert_eq!(name, "test1");
        assert_eq!(dimension, 128);
        assert_eq!(distance, "cosine");

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM __collections", [], |row| row.get(0))
            .unwrap();

        assert_eq!(count, 2, "Both collections should still exist");
    }

    #[test]
    fn test_migration_001_creates_index() {
        let conn = Connection::open_in_memory().unwrap();

        // Create the initial table
        conn.execute(
            "CREATE TABLE __collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                distance TEXT NOT NULL
            )",
            [],
        )
        .unwrap();

        // Run migration
        migrate_001_add_collection_metadata(&conn).unwrap();

        // Verify index exists
        let index_exists: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_collections_needs_reindex'",
                [],
                |row| {
                    let count: i64 = row.get(0)?;
                    Ok(count > 0)
                },
            )
            .unwrap();

        assert!(index_exists, "Index on needs_reindex should be created");
    }
}
