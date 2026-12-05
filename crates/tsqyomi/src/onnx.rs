//! Compatibility for the concrete v6 inference windows in tract 0.22.

use std::collections::HashSet;
use std::path::Path;

use tract_onnx::pb::{
    attribute_proto::AttributeType, tensor_proto::DataType, AttributeProto, GraphProto, NodeProto,
    TensorProto,
};
use tract_onnx::tract_hir::internal::*;

pub(crate) fn load(
    mut reader: impl std::io::Read,
    model_dir: Option<&Path>,
) -> TractResult<InferenceModel> {
    let mut onnx = tract_onnx::onnx().with_ignore_output_shapes(false);
    onnx.op_register.insert("Shape", |_, node| {
        let start = node.get_attr_opt("start")?.unwrap_or(0);
        let end = node.get_attr_opt("end")?;
        Ok((expand(ConcreteShape { start, end }), vec![]))
    });
    let mut proto = onnx.proto_model_for_read(&mut reader)?;
    let graph = proto
        .graph
        .as_mut()
        .context("ONNX model does not contain a graph")?;
    // Exporter hints retain the original symbolic axes, even after the inputs
    // are specialized. Keep the public declarations intact for validation.
    graph.value_info.clear();
    normalize_fp16_layer_norms(graph)?;
    let parsed = onnx.parse(&proto, model_dir.and_then(Path::to_str))?;
    ensure!(
        parsed.unresolved_inputs.is_empty(),
        "unresolved ONNX inputs: {:?}",
        parsed.unresolved_inputs
    );
    Ok(parsed.model)
}

// Tract's Shape emits TDim even when all sizes are known. The model feeds
// those sizes to integer Range/comparison ops, which expect concrete i64.
#[derive(Clone, Debug, Hash)]
struct ConcreteShape {
    start: i64,
    end: Option<i64>,
}

impl ConcreteShape {
    fn values(&self, shape: &[TDim]) -> TractResult<Tensor> {
        let rank = shape.len() as i64;
        let resolve =
            |index: i64| (if index < 0 { rank + index } else { index }).clamp(0, rank) as usize;
        let start = resolve(self.start);
        let end = resolve(self.end.unwrap_or(rank)).max(start);
        let dims = shape[start..end]
            .iter()
            .map(TDim::to_i64)
            .collect::<TractResult<Vec<_>>>()?;
        Ok(tensor1(&dims))
    }
}

impl Expansion for ConcreteShape {
    fn name(&self) -> StaticName {
        "ConcreteShape".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        solver: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 1)?;
        check_output_arity(outputs, 1)?;
        solver.equals(&outputs[0].rank, 1)?;
        solver.equals(&outputs[0].datum_type, DatumType::I64)?;
        solver.given(&inputs[0].shape, |solver, shape| {
            if shape.iter().all(|dimension| dimension.to_i64().is_ok()) {
                solver.equals(&outputs[0].value, self.values(&shape)?.into_arc_tensor())?;
            }
            Ok(())
        })
    }

    fn wire(
        &self,
        name: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let shape = model.outlet_fact(inputs[0])?.shape.to_tvec();
        Ok(tvec!(model.add_const(name, self.values(&shape)?)?))
    }
}

fn normalize_fp16_layer_norms(graph: &mut GraphProto) -> TractResult<()> {
    let half_initializers: HashSet<_> = graph
        .initializer
        .iter()
        .filter(|tensor| tensor.data_type == DataType::Float16 as i32)
        .map(|tensor| tensor.name.as_str())
        .collect();
    let names = graph
        .input
        .iter()
        .chain(&graph.output)
        .map(|value| value.name.as_str())
        .chain(graph.initializer.iter().map(|tensor| tensor.name.as_str()))
        .chain(
            graph
                .node
                .iter()
                .flat_map(|node| node.input.iter().chain(&node.output).map(String::as_str)),
        )
        .collect::<Vec<_>>();
    let mut prefix = "__tsqyomi_layer_norm_".to_owned();
    while names.iter().any(|name| name.starts_with(&prefix)) {
        prefix.push('_');
    }
    let unit_scale = format!("{prefix}unit_scale");
    let mut needs_unit_scale = false;
    let mut nodes = Vec::with_capacity(graph.node.len());
    for (index, mut node) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        let fp32_stash = node
            .attribute
            .iter()
            .find(|attribute| attribute.name == "stash_type")
            .is_none_or(|attribute| attribute.i == DataType::Float as i64);
        if node.op_type != "LayerNormalization"
            || !(node.domain.is_empty() || node.domain == "ai.onnx")
            || !fp32_stash
            || !node
                .input
                .get(1)
                .is_some_and(|scale| half_initializers.contains(scale.as_str()))
        {
            nodes.push(node);
            continue;
        }
        ensure!(
            (2..=3).contains(&node.input.len()) && !node.output.is_empty(),
            "invalid LayerNormalization signature"
        );
        // Tract casts the scale/bias to the stash type, leaving the primary
        // output in fp32. Apply those operations in fp16 as ONNX specifies.
        needs_unit_scale = true;
        let wire = |suffix| format!("{prefix}{index}_{suffix}");
        let input = std::mem::replace(&mut node.input[0], wire("input"));
        let scale = std::mem::replace(&mut node.input[1], unit_scale.clone());
        let bias = if node.input.len() == 3 {
            node.input.pop().filter(|name| !name.is_empty())
        } else {
            None
        };
        let output = std::mem::replace(&mut node.output[0], wire("normalized"));
        nodes.push(cast(input, wire("input"), DataType::Float));
        nodes.push(node);
        nodes.push(cast(
            wire("normalized"),
            wire("normalized_half"),
            DataType::Float16,
        ));
        let scaled = if bias.is_some() {
            wire("scaled")
        } else {
            output.clone()
        };
        nodes.push(NodeProto {
            op_type: "Mul".into(),
            input: vec![wire("normalized_half"), scale],
            output: vec![scaled],
            ..Default::default()
        });
        if let Some(bias) = bias {
            nodes.push(NodeProto {
                op_type: "Add".into(),
                input: vec![wire("scaled"), bias],
                output: vec![output],
                ..Default::default()
            });
        }
    }
    graph.node = nodes;
    if needs_unit_scale {
        graph.initializer.push(TensorProto {
            name: unit_scale,
            data_type: DataType::Float as i32,
            float_data: vec![1.0],
            ..Default::default()
        });
    }
    Ok(())
}

fn cast(input: String, output: String, datum_type: DataType) -> NodeProto {
    NodeProto {
        op_type: "Cast".into(),
        input: vec![input],
        output: vec![output],
        attribute: vec![AttributeProto {
            name: "to".into(),
            r#type: AttributeType::Int as i32,
            i: datum_type as i64,
            ..Default::default()
        }],
        ..Default::default()
    }
}
