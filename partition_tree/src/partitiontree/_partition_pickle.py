from partitiontree import _restore_estimator


class PartitionArtifactMixin:
    _native_fitted_attributes = ()

    def _set_native_backend(self, backend):
        setattr(self, self._artifact_backend, backend)

    def __reduce_ex__(self, protocol):
        if "_artifact_adapter" not in type(self).__dict__:
            return super().__reduce_ex__(protocol)
        metadata = vars(self).copy()
        native = metadata.pop(self._artifact_backend, None)
        for name in self._native_fitted_attributes:
            metadata.pop(name, None)
        artifact = None if native is None else native.to_bytes()
        return _restore_estimator, (1, self._artifact_adapter, metadata, artifact)
