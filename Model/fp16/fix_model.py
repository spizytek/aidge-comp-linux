import onnx
p = "enc_fp16w.onnx"
m = onnx.load(p); g = m.graph
casts  = [n for n in g.node if n.op_type == "Cast"]
others = [n for n in g.node if n.op_type != "Cast"]
del g.node[:]; g.node.extend(casts + others)
onnx.save(m, p)