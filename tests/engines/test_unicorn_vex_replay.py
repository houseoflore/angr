from __future__ import annotations

import unittest

import pyvex

import angr
from angr import claripy
from angr import sim_options as o
from angr.engines.successors import SimSuccessors
from angr.errors import SimMissingTempError
from angr.state_plugins.inspect import BP_AFTER
from angr.state_plugins.unicorn_engine import _UC_NATIVE
from angr.state_plugins.unicorn_engine import unicorn as uc_module


@unittest.skipIf(uc_module is None or _UC_NATIVE is None, "unicorn or angr native unicornlib is not installed")
class TestUnicornVexReplay(unittest.TestCase):
    def test_smc_symbolic_reg_replay_aligns_tyenv_and_stmt_indices(self):
        # sim_unicorn.cpp (State::lift) always lifts with opt_level=1 and cross_insn_opt=True,
        # whereas VEXLifter downgrades to opt_level=0 when selfmodifying_code=True.
        # Ensure SimEngineUnicorn replays against an opt_level=1 IRSB loaded from live memory
        # and propagates the symbolic result accurately.
        code = (
            b"\x48\x89\xd8"  # mov rax, rbx
            b"\x48\xc1\xe0\x02"  # shl rax, 2
            b"\x48\x8d\x44\x18\x07"  # lea rax, [rax + rbx + 7]
            b"\x48\x89\x01"  # mov [rcx], rax
            b"\x90\xc3"  # nop; ret
            b"\x90\x90\x90\x90"  # mapped return target at 0x10011
        )
        proj = angr.load_shellcode(code, arch="AMD64", load_address=0x10000, selfmodifying_code=True)
        state = proj.factory.blank_state(
            addr=0x10000,
            add_options=o.unicorn | {o.UNICORN_SYM_REGS_SUPPORT, o.ZERO_FILL_UNCONSTRAINED_MEMORY},
        )
        sym_rbx = claripy.BVS("sym_rbx", 64)
        state.regs.rbx = sym_rbx
        state.regs.rcx = 0x20000
        state.regs.rsp = 0x30000
        state.memory.store(0x20000, claripy.BVV(0, 64))
        state.memory.store(0x30000, claripy.BVV(0x10011, 64), endness=proj.arch.memory_endness)

        succ = proj.factory.successors(state, extra_stop_points={0x10011})
        self.assertEqual(succ.sort, "Unicorn")
        self.assertEqual(len(succ.flat_successors), 1)
        out_state = succ.flat_successors[0]
        stored = out_state.memory.load(0x20000, 8, endness=proj.arch.memory_endness)
        self.assertTrue(stored.symbolic)
        self.assertEqual(out_state.solver.eval(stored, extra_constraints=[sym_rbx == 10]), 57)

    def test_truncated_block_cache_does_not_collide_with_full_block(self):
        # Replaying a truncated prefix at 0x10000 first must not poison _block_details_cache
        # when the full block at 0x10000 is subsequently replayed.
        code = (
            b"\x48\x83\xc0\x01"  # 0x10000: add rax, 1 (4 bytes)
            b"\x48\x83\xc3\x02"  # 0x10004: add rbx, 2 (4 bytes)
            b"\x48\x01\xd8"  # 0x10008: add rax, rbx (3 bytes)
            b"\xc3"  # 0x1000b: ret (1 byte)
        )
        proj = angr.load_shellcode(code, arch="AMD64", load_address=0x10000)
        engine = proj.factory.default_engine
        state = proj.factory.blank_state(addr=0x10000)
        engine.state = state
        engine.successors = SimSuccessors(0x10000, state)
        engine._instr_mem_write_addrs = set()

        engine._execute_block_instrs_in_vex(
            {
                "block_addr": 0x10000,
                "block_size": 4,
                "registers": [],
                "stmts": [],
                "has_symbolic_exit": False,
            }
        )
        full_irsb = pyvex.lift(code, 0x10000, proj.arch, max_bytes=len(code), opt_level=1, cross_insn_opt=True)
        last_put_idx = max(i for i, st in enumerate(full_irsb.statements) if isinstance(st, pyvex.IRStmt.Put))
        state.regs.rax = claripy.BVS("sym_rax", 64)
        state.regs.rbx = 5
        engine._execute_block_instrs_in_vex(
            {
                "block_addr": 0x10000,
                "block_size": len(code),
                "registers": [],
                "stmts": [
                    {"stmt_idx": i, "mem_dep": []}
                    for i in range(last_put_idx + 1)
                    if not isinstance(full_irsb.statements[i], pyvex.IRStmt.IMark)
                ],
                "has_symbolic_exit": False,
            }
        )
        del engine._instr_mem_write_addrs
        self.assertTrue(state.regs.rax.symbolic)

    def test_vex_replay_exception_cleans_up_inspect_breakpoints_and_preserves_mem_write_bp(self):
        # 1) If _handle_vex_stmt raises SimMissingTempError during replay, temporary
        #    _save_mem_write_addrs breakpoints must not leak onto state.inspect.
        # 2) User mem_write breakpoints must be preserved on successor states (not overwritten
        #    with mem_read breakpoints) and empty stmts with has_symbolic_exit=True must work.
        code = b"\x48\x83\xc0\x01\xc3"  # add rax, 1; ret
        proj = angr.load_shellcode(code, arch="AMD64", load_address=0x10000)
        engine = proj.factory.default_engine
        state = proj.factory.blank_state(addr=0x10000)
        state.regs.rsp = 0x30000
        state.memory.store(0x30000, claripy.BVV(0x40000, 64), endness=proj.arch.memory_endness)

        write_events = []
        user_bp = state.inspect.b("mem_write", when=BP_AFTER, action=lambda s: write_events.append(s.addr))

        engine.state = state
        engine.successors = SimSuccessors(0x10000, state)
        engine._instr_mem_write_addrs = set()
        irsb = engine._get_vex_block_details(0x10000, len(code))
        bad_stmt = pyvex.IRStmt.Put(pyvex.IRExpr.RdTmp(len(irsb.tyenv.types) + 99), proj.arch.registers["rax"][0])
        irsb.statements.append(bad_stmt)

        with self.assertRaises(SimMissingTempError):
            engine._execute_block_instrs_in_vex(
                {
                    "block_addr": 0x10000,
                    "block_size": len(code),
                    "registers": [],
                    "stmts": [{"stmt_idx": len(irsb.statements) - 1, "mem_dep": []}],
                    "has_symbolic_exit": False,
                }
            )
        del engine._instr_mem_write_addrs
        irsb.statements.pop()

        self.assertEqual(state.inspect._breakpoints["mem_write"], [user_bp])
        # Subsequent memory stores on state must not crash with AttributeError('_instr_mem_write_addrs')
        state.memory.store(0x20000, claripy.BVV(0x1234, 64))
        self.assertEqual(len(write_events), 1)

        # Empty stmts + has_symbolic_exit=True must not raise UnboundLocalError and must keep user_bp on successors
        jmp_proj = angr.load_shellcode(b"\xeb\x00\x90", arch="AMD64", load_address=0x10000)
        jmp_engine = jmp_proj.factory.default_engine
        jmp_state = jmp_proj.factory.blank_state(addr=0x10000)
        jmp_bp = jmp_state.inspect.b("mem_write", when=BP_AFTER, action=lambda s: write_events.append(s.addr))
        jmp_engine.state = jmp_state
        jmp_engine.successors = SimSuccessors(0x10000, jmp_state)
        jmp_engine._execute_block_instrs_in_vex(
            {
                "block_addr": 0x10000,
                "block_size": 2,
                "registers": [],
                "stmts": [],
                "has_symbolic_exit": True,
            }
        )
        self.assertEqual(len(jmp_engine.successors.successors), 1)
        for succ_state in jmp_engine.successors.successors:
            self.assertEqual(succ_state.inspect._breakpoints["mem_write"], [jmp_bp])


if __name__ == "__main__":
    unittest.main()
