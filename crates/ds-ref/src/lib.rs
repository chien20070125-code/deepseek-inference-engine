//! `ds-ref`: a CPU reference implementation of the whole DeepSeek V4.1 Flash forward pass on the real GGUF weights.
//!
//! Plain Rust, f32 values with f64 accumulation in dot products and norms, threads only for the large mat-vecs.
//! Dense weights are held in RAM as their GGUF bytes and decoded row by row with `ds-quant`; routed experts and Engram
//! rows are read from the shard files when a token uses them. One token at a time ([`Model::forward`]) with a simple
//! growing [`State`]. See `NOTICE.md` for what was ported.

pub mod dspark;
pub mod engram;
pub mod mat;
pub mod model;
pub mod ops;

pub use model::{Config, LayerDetail, Model, Options, SparseDetail, State, Trace};
