//! Sequential headless jobs, keeping only one input/deformed mesh in memory.

use std::io;
use std::path::PathBuf;

use crate::component::CurvatureComponent;
use crate::io::MeshFormat;
use crate::math::{CurvatureParams, DeformDiagnostics};
use crate::mesh::Mesh;

#[derive(Clone, Debug)]
pub struct BatchJob {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub params: CurvatureParams,
    pub output_format: MeshFormat,
}

#[derive(Debug)]
pub struct BatchResult {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    /// Failure of one job does not prevent subsequent jobs from running.
    pub result: io::Result<DeformDiagnostics>,
}

/// Read, subdivide if requested, bend, and export each job in order.
/// Existing output files are replaced. Parent directories must already exist.
pub fn run_batch(jobs: &[BatchJob]) -> Vec<BatchResult> {
    jobs.iter()
        .map(|job| BatchResult {
            input_path: job.input_path.clone(),
            output_path: job.output_path.clone(),
            result: run_one(job),
        })
        .collect()
}

fn run_one(job: &BatchJob) -> io::Result<DeformDiagnostics> {
    if let Some(message) = job.params.validation_error() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, message));
    }
    let mesh = Mesh::load(&job.input_path)?;
    let mut component = CurvatureComponent::new(mesh);
    component.set_params(job.params);
    let (mesh, diagnostics) = component.update();
    mesh.save(&job.output_path, job.output_format)?;
    Ok(diagnostics)
}
