use std::path::Path;

use tract_onnx::tract_hir::internal::*;

pub(crate) fn load(
    mut reader: impl std::io::Read,
    model_dir: Option<&Path>,
) -> TractResult<InferenceModel> {
    // Intermediate shape hints retain symbolic axes when inputs are specialized.
    let onnx = tract_onnx::onnx()
        .with_ignore_output_shapes(false)
        .with_ignore_value_info(true);
    let proto = onnx.proto_model_for_read(&mut reader)?;
    let parsed = onnx.parse(&proto, model_dir.and_then(Path::to_str))?;
    ensure!(
        parsed.unresolved_inputs.is_empty(),
        "unresolved ONNX inputs: {:?}",
        parsed.unresolved_inputs
    );
    Ok(parsed.model)
}
