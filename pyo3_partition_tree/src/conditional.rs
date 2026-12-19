//! Batch operations on Rust conditional laws.
use crate::frame::PyPTFrame;
use partition_tree::ConditionalDistributions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Match named observed features and return positions in the original reference.
#[pyfunction]
#[pyo3(signature = (x, over, reference, reference_sample_weights=None))]
pub(crate) fn _marginal_reference(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    over: Vec<String>,
    reference: &Bound<'_, PyAny>,
    reference_sample_weights: Option<Vec<f64>>,
) -> PyResult<(Vec<usize>, Vec<Vec<(usize, f64)>>, Vec<usize>)> {
    let x = PyPTFrame::from_data(x)?;
    let reference = PyPTFrame::from_data(reference)?;
    py.allow_threads(|| {
        partition_tree::predict::MarginalReference::match_rows(
            &x.inner,
            &over,
            &reference.inner,
            reference_sample_weights.as_deref(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyConditionalDistributions(ConditionalDistributions);

impl From<ConditionalDistributions> for PyConditionalDistributions {
    fn from(inner: ConditionalDistributions) -> Self {
        Self(inner)
    }
}

#[pymethods]
impl PyConditionalDistributions {
    #[pyo3(signature = (n, seed=None))]
    fn sample(&self, py: Python<'_>, n: usize, seed: Option<u64>) -> PyResult<PyPTFrame> {
        py.allow_threads(|| self.0.sample(n, seed))
            .map(PyPTFrame::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn probability(
        &self,
        py: Python<'_>,
        constraints: Vec<(String, String, Py<PyAny>)>,
    ) -> PyResult<Vec<f64>> {
        use partition_tree::predict::events::{Event, EventOperator};
        use partition_tree::rule::DynValue;
        let mut events = Vec::with_capacity(constraints.len());
        for (field, operator, value) in constraints {
            let operator = match operator.as_str() {
                "<" => EventOperator::Less,
                "<=" => EventOperator::LessEqual,
                "==" => EventOperator::Equal,
                ">=" => EventOperator::GreaterEqual,
                ">" => EventOperator::Greater,
                _ => return Err(PyValueError::new_err("unsupported event operator")),
            };
            let value = value.bind(py);
            let value = if let Ok(label) = value.extract::<PyRef<PyPTFrame>>() {
                use arrow_array::cast::AsArray;
                let batch = label.inner.batch();
                if batch.num_rows() != 1 || batch.num_columns() != 1 || batch.column(0).is_null(0) {
                    return Err(PyValueError::new_err("expected one category label"));
                }
                let labels = arrow_cast::cast(batch.column(0), &arrow_schema::DataType::Utf8)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                let code = self
                    .0
                    .category_code(&field, labels.as_string::<i32>().value(0))
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
                    .ok_or_else(|| PyValueError::new_err("expected a categorical output"))?;
                DynValue::Categorical(code)
            } else if value.is_instance_of::<pyo3::types::PyBool>() {
                return Err(PyValueError::new_err("numeric event requires a number"));
            } else if value.is_instance_of::<pyo3::types::PyInt>() {
                DynValue::Integer(value.extract()?)
            } else {
                DynValue::Continuous(value.extract::<f64>()?)
            };
            events.push(Event {
                field,
                operator,
                value,
            });
        }
        py.allow_threads(|| self.0.probability(&events))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn take(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<Self> {
        py.allow_threads(|| self.0.take(&indices))
            .map(Self::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn select_outputs(&self, py: Python<'_>, names: Vec<String>) -> PyResult<Self> {
        let names = names.iter().map(String::as_str).collect::<Vec<_>>();
        py.allow_threads(|| self.0.select_outputs(&names))
            .map(Self::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn quantiles(&self, py: Python<'_>, p: f64) -> PyResult<PyPTFrame> {
        py.allow_threads(|| self.0.quantiles(p))
            .map(PyPTFrame::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn weighted_mixture(
        &self,
        py: Python<'_>,
        groups: Vec<Vec<(usize, f64)>>,
        query_groups: Vec<usize>,
    ) -> PyResult<Self> {
        py.allow_threads(|| {
            self.0
                .take(&(0..self.0.len()).collect::<Vec<_>>())?
                .weighted_mixture(groups, query_groups)
        })
        .map(Self::from)
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn mean(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        py.allow_threads(|| self.0.mean())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn means(&self, py: Python<'_>) -> PyResult<Vec<Vec<f64>>> {
        py.allow_threads(|| self.0.means())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn density(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let y = PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.0.density(&y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn point_density(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let y = PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.0.point_density(&y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn probability_mass(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let y = PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.0.probability_mass(&y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn cdf(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let y = PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.0.cdf(&y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn quantile(&self, py: Python<'_>, probabilities: Vec<f64>) -> PyResult<PyPTFrame> {
        py.allow_threads(|| self.0.quantile(&probabilities))
            .map(PyPTFrame::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
