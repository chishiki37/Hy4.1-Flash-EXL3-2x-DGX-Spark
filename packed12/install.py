"""Apply to an isolated, clean ExLlamaV3 a7c9ade checkout, not a running service."""

import sys, pathlib

p = pathlib.Path(sys.argv[1]) / "exllamav3/modules/attention_fn/bc_mla.py"
s = p.read_text()
changes = [
    (
        "        self.bc = ext.BC_MLAttention(",
        """        import packed
        self._packed_q = packed.pack(m.w_uk_flat,True)
        self._use_packed_v = m.w_uv_flat.shape == (512,32*256)
        self._packed_v = packed.pack(m.w_uv_flat,False) if self._use_packed_v else m.w_uv_flat
        self._kernel_q,self._kernel_v = packed.load()
        self.bc = ext.BC_MLAttention(""",
    ),
    ("w_uk_flat = m.w_uk_flat,", "w_uk_flat = self._packed_q,"),
    ("w_uv_flat = m.w_uv_flat,", "w_uv_flat = self._packed_v,"),
    (
        "k_stage, k_absorb, k_append, k_split, k_combine, k_unfold,",
        "k_stage, self._kernel_q, k_append, k_split, k_combine, self._kernel_v if self._use_packed_v else k_unfold,",
    ),
    (
        "triton.cdiv(R, absorb_bm), D_c // 128, triton.cdiv(R, unfold_bm),",
        "8, triton.cdiv(R, 8), 4 * triton.cdiv(R, 8) if self._use_packed_v else triton.cdiv(R, unfold_bm),",
    ),
]
for a, b in changes:
    if s.count(a) != 1:
        raise RuntimeError("source mismatch: " + a)
    s = s.replace(a, b)
compile(s, str(p), "exec")
p.write_text(s)
