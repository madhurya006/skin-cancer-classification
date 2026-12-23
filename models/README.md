# Model weights

`ResNet50_model.h5` is intentionally not included in this Git-ready source archive because it is a
large generated model artifact (about 409 MB) and should be distributed as a versioned release asset
or stored in an approved model registry.

Place the file here before starting the application:

```text
models/ResNet50_model.h5
```

The expected model architecture and preprocessing are defined in the project source. Do not commit
private datasets, trained weights, or evaluation data unless you have permission to redistribute them.
