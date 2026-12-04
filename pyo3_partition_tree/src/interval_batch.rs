use partition_tree::predict::IntervalBatch;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass(module = "pyo3_partition_tree")]
pub(crate) struct PyIntervalBatch(pub(crate) IntervalBatch);

#[pymethods]
impl PyIntervalBatch {
    fn __len__(&self) -> usize {
        self.0.len()
    }
    #[getter]
    fn right_at_cut(&self) -> bool {
        self.0.right_at_cut()
    }
    fn segments(&self) -> Vec<Vec<(f64, f64, f64)>> {
        self.0.segments()
    }
    fn take(&self, indices: Vec<usize>) -> PyResult<Self> {
        self.0
            .take(&indices)
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn density(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0
            .density(&x)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn cdf(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0
            .cdf(&x)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn quantile(&self, p: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0
            .quantile(&p)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
