from partition_tree import _restore_estimator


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


class FlowArtifactMixin(PartitionArtifactMixin):
    _native_fitted_attributes = (
        "n_members_", "member_layer_counts_", "learning_rates_", "split_counts_",
        "validation_losses_", "target_kind_", "quantized_resolution_",
        "quantized_domain_indices_", "domain_",
    )

    def _set_native_backend(self, backend):
        super()._set_native_backend(backend)
        self.n_members_ = backend.n_members
        self.member_layer_counts_ = list(backend.member_layer_counts)
        self.learning_rates_ = backend.fitted_learning_rates()
        self.split_counts_ = backend.fitted_split_counts()
        self.validation_losses_ = backend.validation_losses
        self.target_kind_ = backend.target_kind
        if self.target_kind_ == "quantized_continuous":
            self.quantized_resolution_ = backend.quantized_resolution
            self.quantized_domain_indices_ = tuple(backend.quantized_domain_indices)
            self.domain_ = tuple(backend.quantized_domain)
        else:
            for name in ("quantized_resolution_", "quantized_domain_indices_", "domain_"):
                self.__dict__.pop(name, None)
