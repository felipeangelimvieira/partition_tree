use std::sync::Arc;

use arrow_array::{Array, RecordBatch, RecordBatchOptions};
use arrow_pyarrow::{FromPyArrow, ToPyArrow};
use arrow_schema::{DataType, Schema};
use partition_tree::frame::{FieldSemantics, PTFrame};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

#[pyclass(name = "Field", module = "pyo3_partition_tree", frozen)]
pub struct PyField {
    field: arrow_schema::Field,
    semantics: partition_tree::frame::FieldSemantics,
}

#[pymethods]
impl PyField {
    #[getter]
    fn outcome_form(&self) -> crate::PyOutcomeForm {
        self.semantics.outcome_form().into()
    }

    #[getter]
    fn domain(&self) -> Option<crate::Domain> {
        self.semantics.domain.map(|inner| crate::Domain {
            inner: inner.domain(),
            support: self.semantics.support,
        })
    }
    #[getter]
    fn support(&self) -> Option<(f64, f64)> {
        self.semantics.support.map(|s| s.bounds())
    }

    #[getter]
    fn observation(&self) -> &str {
        if self.semantics.observation == "range" {
            "interval"
        } else {
            &self.semantics.observation
        }
    }
    #[getter]
    fn resolution(&self) -> Option<f64> {
        match self.semantics.domain {
            Some(partition_tree::dataset_view::LogicalDType::QuantizedContinuous(spec)) => {
                Some(spec.resolution())
            }
            _ => None,
        }
    }
    #[getter]
    fn reference_measure(&self) -> Option<&str> {
        self.semantics.reference_measure.as_deref()
    }
    #[getter]
    fn atom_weight(&self) -> Option<f64> {
        self.semantics.atom_weight
    }
    #[getter]
    fn dtype(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(self
            .field
            .to_pyarrow(py)?
            .bind(py)
            .getattr("type")?
            .unbind())
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.semantics == other.semantics
            && self.field.data_type() == other.field.data_type()
            && self.field.dict_is_ordered() == other.field.dict_is_ordered()
    }
}

#[pyclass(name = "PTFrame", module = "pyo3_partition_tree", frozen)]
pub struct PyPTFrame {
    pub(crate) inner: Arc<PTFrame>,
}

impl From<PTFrame> for PyPTFrame {
    fn from(frame: PTFrame) -> Self {
        Self {
            inner: Arc::new(frame),
        }
    }
}

fn table_from_columns<'py>(
    arrow: &Bound<'py, PyAny>,
    columns: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = columns.py();
    let normalized = PyDict::new(py);
    let mut extended = Vec::new();
    let ndarray = py.import("numpy")?.getattr("ndarray")?;
    for (name, value) in columns.iter() {
        if !value.is_instance(&ndarray)? {
            normalized.set_item(name, value)?;
            continue;
        }
        if value.getattr("ndim")?.extract::<usize>()? != 1 {
            return Err(PyValueError::new_err(format!(
                "column {name} must be a one-dimensional array"
            )));
        }
        let dtype = value.getattr("dtype")?;
        let kind: String = dtype.getattr("kind")?.extract()?;
        let label: String = dtype.getattr("name")?.extract()?;
        let width: usize = dtype.getattr("itemsize")?.extract()?;
        if kind == "f" && [2, 4, 8].contains(&width) {
            let native = format!("=f{width}");
            // NumPy long double can have a distinct type number but binary64 representation.
            let value = if dtype.getattr("isnative")?.is_truthy()? {
                value.call_method1("view", (&native,))?
            } else {
                value.call_method1("astype", (&native,))?
            };
            normalized.set_item(name, value)?;
        } else if kind == "f" || label == "bfloat16" || label.starts_with("float") {
            let numpy = py.import("numpy")?;
            let underlying = numpy.call_method1("asarray", (&value,))?;
            let bytes = underlying.call_method0("tobytes")?;
            let buffer = arrow.call_method1("py_buffer", (bytes,))?;
            let physical = arrow.call_method1("binary", (width,))?;
            let raw = arrow.getattr("Array")?.call_method1(
                "from_buffers",
                (physical, value.len()?, [py.None().into_bound(py), buffer]),
            )?;
            let numeric = underlying.call_method1("astype", ("float64",))?;
            let restored = numeric.call_method1("astype", (&dtype,))?;
            let unequal = numpy.call_method1("not_equal", (&underlying, restored))?;
            let nan = numpy.call_method1("isnan", (&underlying,))?;
            let inexact =
                numpy.call_method1("logical_and", (unequal, nan.call_method0("__invert__")?))?;
            let numeric_args = PyDict::new(py);
            numeric_args.set_item("mask", inexact)?;
            let exact = arrow.call_method("array", (numeric,), Some(&numeric_args))?;
            let struct_args = PyDict::new(py);
            struct_args.set_item("names", ["raw", "numeric"])?;
            if value.hasattr("mask")? {
                let missing = py
                    .import("numpy.ma")?
                    .call_method1("getmaskarray", (&value,))?;
                struct_args.set_item("mask", arrow.call_method1("array", (missing,))?)?;
            }
            let array = arrow.getattr("StructArray")?.call_method(
                "from_arrays",
                ([raw, exact],),
                Some(&struct_args),
            )?;
            let meta = PyDict::new(py);
            meta.set_item("pt.numpy_dtype", dtype.getattr("str")?)?;
            meta.set_item("pt.numpy_type", label)?;
            extended.push((name.clone(), meta));
            normalized.set_item(name, array)?;
        } else {
            normalized.set_item(name, value)?;
        }
    }
    let mut table = arrow.call_method1("table", (normalized,))?;
    for (name, meta) in extended {
        let schema = table.getattr("schema")?;
        let i = schema.call_method1("get_field_index", (&name,))?;
        let field = schema
            .call_method1("field", (&name,))?
            .call_method1("with_metadata", (meta,))?;
        let column = table.call_method1("column", (name,))?;
        table = table.call_method1("set_column", (i, field, column))?;
    }
    Ok(table)
}

impl PyPTFrame {
    /// Build an immutable native frame from columnar Python data.
    pub(crate) fn from_data(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(frame) = data.extract::<PyRef<Self>>() {
            return Ok(Self {
                inner: Arc::clone(&frame.inner),
            });
        }

        // A zero-column producer can carry a row count that its Arrow export discards.
        if let Some((rows, 0)) = data
            .getattr("shape")
            .ok()
            .and_then(|shape| shape.extract::<(usize, usize)>().ok())
        {
            return Ok(PTFrame::empty_with_height(rows).into());
        }
        let py = data.py();
        let arrow = py.import("pyarrow")?;
        let batch = if data.is_instance(&arrow.getattr("RecordBatch")?)? {
            data.clone()
        } else {
            let table = if data.is_instance(&arrow.getattr("Table")?)? {
                data.clone()
            } else if data.hasattr("iloc")? {
                let frame = if data.hasattr("columns")? {
                    data.clone()
                } else {
                    data.call_method0("to_frame")?
                };
                let kwargs = PyDict::new(py);
                kwargs.set_item("preserve_index", false)?;
                match arrow
                    .getattr("Table")?
                    .call_method("from_pandas", (&frame,), Some(&kwargs))
                {
                    Ok(table) => table,
                    Err(error)
                        if error.is_instance(py, &arrow.getattr("ArrowNotImplementedError")?) =>
                    {
                        let columns = PyDict::new(py);
                        for pair in frame.call_method0("items")?.try_iter()? {
                            let (name, series): (Bound<PyAny>, Bound<PyAny>) = pair?.extract()?;
                            let dtype = series.getattr("dtype")?;
                            let dtype_name: String = dtype.getattr("name")?.extract()?;
                            let value = if dtype.getattr("kind")?.extract::<String>()? == "f"
                                || dtype_name == "bfloat16"
                                || dtype_name.starts_with("float")
                            {
                                let mask = series.call_method0("isna")?.call_method0("to_numpy")?;
                                py.import("numpy.ma")?.call_method1(
                                    "MaskedArray",
                                    (series.call_method0("to_numpy")?, mask),
                                )?
                            } else {
                                series
                            };
                            let key = name.str()?;
                            if columns.contains(&key)? {
                                return Err(PyValueError::new_err(format!(
                                    "duplicate field {key}"
                                )));
                            }
                            columns.set_item(key, value)?;
                        }
                        table_from_columns(&arrow, &columns)?
                    }
                    Err(error) => return Err(error),
                }
            } else if data.is_instance(&py.import("numpy")?.getattr("ndarray")?)? {
                let shape: Vec<usize> = data.getattr("shape")?.extract()?;
                let columns = PyDict::new(py);
                match shape.as_slice() {
                    [_] => columns.set_item("0", data)?,
                    [_, width] => {
                        let transposed = data.getattr("T")?;
                        for index in 0..*width {
                            columns.set_item(index.to_string(), transposed.get_item(index)?)?;
                        }
                    }
                    _ => {
                        return Err(PyValueError::new_err(
                            "expected a one- or two-dimensional array",
                        ));
                    }
                }
                table_from_columns(&arrow, &columns)?
            } else if data.hasattr("__arrow_c_array__")? && !data.hasattr("__arrow_c_stream__")? {
                let columns = PyDict::new(py);
                columns.set_item("0", arrow.call_method1("array", (data,))?)?;
                arrow.call_method1("table", (columns,))?
            } else if let Ok(columns) = data.downcast::<PyDict>() {
                table_from_columns(&arrow, columns)?
            } else {
                arrow.call_method1("table", (data,))?
            };

            let batches = table
                .call_method0("combine_chunks")?
                .call_method0("to_batches")?;
            match batches.len()? {
                0 => {
                    let columns = table
                        .getattr("columns")?
                        .try_iter()?
                        .map(|column| column?.call_method0("combine_chunks"))
                        .collect::<PyResult<Vec<_>>>()?;
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("schema", table.getattr("schema")?)?;
                    arrow.getattr("RecordBatch")?.call_method(
                        "from_arrays",
                        (columns,),
                        Some(&kwargs),
                    )?
                }
                1 => batches.get_item(0)?,
                _ => {
                    return Err(PyValueError::new_err(
                        "column exceeds Arrow's contiguous buffer limit",
                    ));
                }
            }
        };

        // Arrow exports may alias writable NumPy memory, including nested dictionaries.
        let snapshot = batch.call_method1(
            "copy_to",
            (arrow.call_method0("default_cpu_memory_manager")?,),
        )?;
        let batch = RecordBatch::from_pyarrow_bound(&snapshot)?;
        // Arrow's FFI field importer omits dictionary ordering.
        let fields = batch
            .schema_ref()
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let mut field = field.as_ref().clone();
                if matches!(field.data_type(), DataType::Dictionary(_, _)) {
                    let ordered = snapshot
                        .getattr("schema")?
                        .call_method1("field", (index,))?
                        .getattr("type")?
                        .getattr("ordered")?
                        .extract::<bool>()?;
                    field = field.with_dict_is_ordered(ordered);
                }
                Ok(field)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let schema = Schema::new_with_metadata(fields, batch.schema_ref().metadata().clone());
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        let batch =
            RecordBatch::try_new_with_options(Arc::new(schema), batch.columns().to_vec(), &options)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        PTFrame::from_batch(batch)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }
}

#[pymethods]
impl PyPTFrame {
    #[new]
    #[pyo3(signature = (data, *, schema=None))]
    fn new(data: &Bound<'_, PyAny>, schema: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut intervals = Vec::new();
        let columns = PyDict::new(data.py());
        let normalized = if data.hasattr("items")? && !data.hasattr("iloc")? {
            for pair in data.call_method0("items")?.try_iter()? {
                let (key, value): (Bound<PyAny>, Bound<PyAny>) = pair?.extract()?;
                if let Ok(interval) = value.extract::<PyRef<crate::observations::PyInterval>>() {
                    let name: String = key.extract()?;
                    intervals.push(name.clone());
                    columns.set_item(key, interval.normalized(data.py(), &name)?)?;
                } else {
                    columns.set_item(key, value)?;
                }
            }
            columns.as_any()
        } else {
            data
        };
        let mut frame = Self::from_data(normalized)?;
        if let Some(schema) = schema {
            for pair in schema.call_method0("items")?.try_iter()? {
                let (key, value): (Bound<PyAny>, Bound<PyAny>) = pair?.extract()?;
                let name = key.extract::<String>()?;
                let field = frame
                    .inner
                    .batch()
                    .schema()
                    .field_with_name(&name)
                    .map_err(|_| PyValueError::new_err(format!("unknown schema field {name:?}")))?
                    .clone();
                let mut metadata = field.metadata().clone();
                let interval = intervals.contains(&name);
                if interval {
                    metadata.insert("pt.observation".into(), "range".into());
                }
                if let Ok(saved) = value.extract::<PyRef<PyField>>() {
                    if interval && saved.semantics.observation != "range" {
                        return Err(PyValueError::new_err(format!(
                            "field {name:?}: conflicting observation semantics"
                        )));
                    }
                    if saved.field.data_type() != field.data_type()
                        || saved.field.dict_is_ordered() != field.dict_is_ordered()
                    {
                        return Err(PyValueError::new_err(format!(
                            "field {name:?}: saved field has incompatible physical dtype"
                        )));
                    }
                    let current = FieldSemantics::decode(&field).map_err(PyValueError::new_err)?;
                    if FieldSemantics::METADATA_KEYS
                        .iter()
                        .any(|key| metadata.contains_key(*key))
                        && !interval
                        && current != saved.semantics
                    {
                        return Err(PyValueError::new_err(format!(
                            "field {name:?}: conflicting saved field semantics"
                        )));
                    }
                    for key in FieldSemantics::METADATA_KEYS {
                        metadata.remove(key);
                        if let Some(value) = saved.field.metadata().get(key) {
                            metadata.insert(key.into(), value.clone());
                        }
                    }
                } else {
                    let domain = value.extract::<PyRef<crate::Domain>>()?;
                    let current = FieldSemantics::decode(&field).map_err(PyValueError::new_err)?;
                    if current.declared && current.domain != Some(domain.inner) {
                        return Err(PyValueError::new_err(format!(
                            "field {name:?}: conflicting declared domain"
                        )));
                    }

                    if let Some(support) = domain.support {
                        if current.support.is_some_and(|bounds| bounds != support) {
                            return Err(PyValueError::new_err(format!(
                                "field {name:?}: conflicting support"
                            )));
                        }
                        support.write_metadata(&mut metadata);
                    }
                    metadata.insert("pt.logical_dtype".into(), domain.kind().into());
                    if let Some(step) = domain.resolution() {
                        metadata.insert("pt.resolution".into(), step.to_string());
                    } else {
                        metadata.remove("pt.resolution");
                    }
                }
                frame = frame
                    .inner
                    .with_field_metadata(&name, metadata)
                    .map(Self::from)
                    .map_err(PyValueError::new_err)?;
            }
        }
        for name in intervals {
            let field = frame
                .inner
                .batch()
                .schema_ref()
                .field_with_name(&name)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let mut metadata = field.metadata().clone();
            if metadata.get("pt.observation").map(String::as_str) == Some("range")
                && metadata.contains_key("pt.logical_dtype")
            {
                continue;
            }
            metadata.insert("pt.observation".into(), "range".into());
            metadata
                .entry("pt.logical_dtype".into())
                .or_insert_with(|| "continuous".into());
            frame = frame
                .inner
                .with_field_metadata(&name, metadata)
                .map(Self::from)
                .map_err(PyValueError::new_err)?;
        }
        Ok(frame)
    }

    #[pyo3(signature = (name, *, resolution=None))]
    fn quantize(
        &self,
        name: &Bound<'_, PyAny>,
        resolution: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut selected = Vec::new();
        let step = |field: &str, value: &Bound<'_, PyAny>| -> PyResult<f64> {
            if value.is_instance_of::<PyBool>()
                || value.is_instance(&value.py().import("numpy")?.getattr("bool_")?)?
            {
                return Err(PyValueError::new_err(format!(
                    "field {field:?} resolution {value} must be a positive finite number"
                )));
            }
            value.extract::<f64>()
        };
        if let Ok(name) = name.extract::<String>() {
            let resolution =
                resolution.ok_or_else(|| PyValueError::new_err("resolution is required"))?;
            let resolution = step(&name, resolution)?;
            selected.push((name, resolution));
        } else {
            if resolution.is_some() {
                return Err(PyValueError::new_err("supply resolutions in the mapping"));
            }
            for pair in name.call_method0("items")?.try_iter()? {
                let (name, value): (String, Bound<PyAny>) = pair?.extract()?;
                let resolution = step(&name, &value)?;
                selected.push((name, resolution));
            }
        }
        let selected: Vec<_> = selected
            .iter()
            .map(|(name, step)| (name.as_str(), *step))
            .collect();
        self.inner
            .quantize(&selected)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    fn representatives(&self, name: &str, py: Python<'_>) -> PyResult<PyObject> {
        self.inner
            .representatives(name)
            .map_err(PyValueError::new_err)?
            .to_data()
            .to_pyarrow(py)
    }

    fn intervals(&self, name: &str, py: Python<'_>) -> PyResult<PyObject> {
        self.inner
            .intervals(name)
            .map_err(PyValueError::new_err)?
            .to_data()
            .to_pyarrow(py)
    }

    #[getter]
    fn schema(&self, py: Python<'_>) -> PyResult<PyObject> {
        let fields = PyDict::new(py);
        for field in self.inner.batch().schema_ref().fields() {
            let semantics = partition_tree::frame::FieldSemantics::decode(field)
                .map_err(PyValueError::new_err)?;
            fields.set_item(
                field.name(),
                PyField {
                    field: field.as_ref().clone(),
                    semantics,
                },
            )?;
        }
        Ok(py
            .import("types")?
            .getattr("MappingProxyType")?
            .call1((fields,))?
            .unbind())
    }

    /// Display the frame's HTML preview in a notebook. Requires IPython.
    fn display(slf: Bound<'_, Self>) -> PyResult<()> {
        slf.py()
            .import("IPython.display")?
            .call_method1("display", (slf,))?;
        Ok(())
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let visible = self.inner.slice(0, 10);
        let batch = visible.batch().to_pyarrow(py)?;
        let escape = |value: &str| -> PyResult<String> {
            py.import("html")?
                .call_method1("escape", (value,))?
                .extract()
        };
        let mut html = String::from(
            "<div style=\"overflow-x:auto\"><table class=\"dataframe\"><thead><tr><th></th>",
        );
        let mut columns = Vec::new();
        for field in visible.batch().schema_ref().fields() {
            html.push_str(&format!(
                "<th>{}<br><small>{}</small></th>",
                escape(field.name())?,
                escape(&field.data_type().to_string())?,
            ));
            let values = batch
                .bind(py)
                .call_method1("column", (field.name(),))?
                .call_method0("to_pylist")?;
            columns.push(
                values
                    .try_iter()?
                    .map(|value| escape(&value?.str()?.to_string()))
                    .collect::<PyResult<Vec<_>>>()?,
            );
        }
        html.push_str("</tr></thead><tbody>");
        for row in 0..visible.height() {
            html.push_str(&format!("<tr><th>{row}</th>"));
            for column in &columns {
                html.push_str(&format!("<td>{}</td>", column[row]));
            }
            html.push_str("</tr>");
        }
        let (rows, columns) = self.shape();
        html.push_str(&format!(
            "</tbody></table><p>{rows} rows × {columns} columns</p>",
        ));
        let mut text = String::new();
        for field in visible.batch().schema_ref().fields() {
            if let Some(partition_tree::dataset_view::LogicalDType::QuantizedContinuous(spec)) =
                FieldSemantics::decode(field)
                    .map_err(PyValueError::new_err)?
                    .domain
            {
                let bounds = match visible.intervals(field.name()) {
                    Ok(bounds) => {
                        let low = bounds
                            .column_by_name("low")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<arrow_array::Float64Array>()
                            .unwrap();
                        let high = bounds
                            .column_by_name("high")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<arrow_array::Float64Array>()
                            .unwrap();
                        (0..bounds.len())
                            .map(|row| {
                                if bounds.is_null(row) {
                                    "None".to_string()
                                } else {
                                    format!("[{:?}, {:?})", low.value(row), high.value(row))
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                    Err(_) => "bounds not representable".to_string(),
                };
                let centers = match visible.representatives(field.name()) {
                    Ok(centers) => centers
                        .to_data()
                        .to_pyarrow(py)?
                        .bind(py)
                        .call_method0("to_pylist")?
                        .str()?
                        .to_string(),
                    Err(_) => "representatives not representable".to_string(),
                };
                let raw = batch
                    .bind(py)
                    .call_method1("column", (field.name(),))?
                    .call_method0("to_pylist")?;
                text.push_str(&format!("\n{} grid resolution {}\nraw readings {}\nrepresentatives {}\ninterval bounds {}",
                    field.name(), spec.resolution(), raw, centers, bounds));
            }
        }
        if !text.is_empty() {
            html.push_str(&format!(
                "<details><summary>Measurement details</summary><pre>{}</pre></details>",
                escape(&text)?,
            ));
        }
        html.push_str("</div>");
        Ok(html)
    }

    /// Validate the schema before a framework extracts labels without Arrow metadata.
    fn _validate_scalar_schema(&self) -> PyResult<()> {
        partition_tree::dataset_view::NativeDataset::prediction(
            &self.inner.slice(0, 0),
            &Default::default(),
            &Default::default(),
        )
        .map(|_| ())
        .map_err(PyValueError::new_err)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        let batch = self.inner.batch();
        (batch.num_rows(), batch.num_columns())
    }

    fn __len__(&self) -> usize {
        self.inner.height()
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.height()
    }

    #[getter]
    fn columns(&self) -> Vec<String> {
        self.inner.column_names().map(str::to_owned).collect()
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.columns()
    }

    fn rename(&self, name: &str, replacement: &str) -> PyResult<Self> {
        self.inner
            .rename(name, replacement)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    fn take(&self, rows: Vec<usize>) -> PyResult<Self> {
        self.inner
            .take(&rows)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    fn select(&self, names: Vec<String>) -> PyResult<Self> {
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        self.inner
            .select(&names)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    /// Return a PyArrow RecordBatch sharing this frame's immutable buffers.
    fn to_arrow(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.inner.batch().to_pyarrow(py)
    }

    /// Return a frame sharing the data and carrying updated field semantics.
    #[pyo3(signature = (name, *, logical_dtype=None, resolution=None, reference_measure=None, atom_weight=None, support=None))]
    fn with_field(
        &self,
        name: &str,
        logical_dtype: Option<&str>,
        resolution: Option<f64>,
        reference_measure: Option<&str>,
        atom_weight: Option<f64>,
        support: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let schema = self.inner.batch().schema_ref();
        let field = schema
            .field_with_name(name)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let mut metadata = field.metadata().clone();
        let invalid = |why: &str| PyValueError::new_err(format!("field {name:?}: {why}"));
        if let Some((low, high)) = support {
            partition_tree::frame::ContinuousSupport::new(low, high)
                .map_err(|e| invalid(&e))?
                .write_metadata(&mut metadata);
        }
        if let Some(kind) = logical_dtype {
            if !matches!(
                kind,
                "continuous" | "integer" | "categorical" | "quantized_continuous"
            ) {
                return Err(invalid("unknown logical dtype"));
            }
            metadata.insert("pt.logical_dtype".into(), kind.into());
            if kind != "quantized_continuous" {
                metadata.remove("pt.resolution");
            }
        }
        if let Some(step) = resolution {
            if !step.is_finite()
                || step <= 0.0
                || metadata.get("pt.logical_dtype").map(String::as_str)
                    != Some("quantized_continuous")
            {
                return Err(invalid(
                    "resolution must be positive, finite, and attached to a quantized continuous field",
                ));
            }
            metadata.insert("pt.resolution".into(), step.to_string());
        }
        if metadata.get("pt.logical_dtype").map(String::as_str) == Some("quantized_continuous")
            && !metadata.contains_key("pt.resolution")
        {
            return Err(invalid("quantized continuous fields require a resolution"));
        }
        if let Some(measure) = reference_measure {
            if !matches!(measure, "lebesgue" | "counting" | "lebesgue_plus_zero_atom") {
                return Err(invalid("unknown reference measure"));
            }
            metadata.insert("pt.reference_measure".into(), measure.into());
            if measure != "lebesgue_plus_zero_atom" {
                metadata.remove("pt.atom_weight");
            }
        }
        if let Some(weight) = atom_weight {
            if !weight.is_finite()
                || weight <= 0.0
                || metadata.get("pt.reference_measure").map(String::as_str)
                    != Some("lebesgue_plus_zero_atom")
            {
                return Err(invalid(
                    "atom weight must be positive, finite, and attached to a mixed reference measure",
                ));
            }
            metadata.insert("pt.atom_weight".into(), weight.to_string());
        }
        if metadata.get("pt.reference_measure").map(String::as_str)
            == Some("lebesgue_plus_zero_atom")
            && !metadata.contains_key("pt.atom_weight")
        {
            return Err(invalid("a reference atom requires a weight"));
        }
        self.inner
            .with_field_metadata(name, metadata)
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn from_observations(name: &str, kind: &str, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::observations::from_observations(name, kind, values).map(Self::from)
    }

    fn observations(&self, name: &str, py: Python<'_>) -> PyResult<PyObject> {
        crate::observations::observations(&self.inner, name, py)
    }
}
