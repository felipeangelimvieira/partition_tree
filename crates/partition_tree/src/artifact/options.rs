#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactProfile {
    Production,
    Research,
}

#[derive(Debug, Clone, Copy)]
pub struct ArtifactOptions {
    pub profile: ArtifactProfile,
    pub compress: bool,
}

impl ArtifactOptions {
    pub const fn production() -> Self {
        Self {
            profile: ArtifactProfile::Production,
            compress: true,
        }
    }

    pub const fn research() -> Self {
        Self {
            profile: ArtifactProfile::Research,
            compress: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub max_encoded_bytes: u64,
    pub max_decoded_bytes: u64,
    /// Conservative cumulative heap-allocation allowance for one load.
    ///
    /// Requested bytes remain charged after temporary buffers are released.
    /// Owned decompression buffers, decoded wire collections, runtime model
    /// storage, and bounded validation scratch all consume this one allowance;
    /// caller-owned borrowed input bytes do not. Allocator bookkeeping and
    /// short-lived diagnostic path/error text are operational overhead rather
    /// than model-controlled storage and are not included.
    pub max_allocated_bytes: u64,
    pub max_collection_items: u64,
    pub max_nodes: u32,
    pub max_members: u32,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            max_encoded_bytes: 256 * 1024 * 1024,
            max_decoded_bytes: 1024 * 1024 * 1024,
            max_allocated_bytes: 1024 * 1024 * 1024,
            max_collection_items: 10_000_000,
            max_nodes: 10_000_000,
            max_members: 1_000_000,
        }
    }
}
