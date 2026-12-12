"""Exercise production EMA methods without loading Wan models or GPUs."""
import ast
from pathlib import Path
import unittest
import torch

source = Path(__file__).resolve().parents[1] / "model" / "dmd.py"
module = ast.parse(source.read_text())
cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "DMD")
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in {"_update_timestep_z", "_get_z_normalizer"}]
namespace = {"torch": torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(source), "exec"), namespace)

class Normalizer:
    _update_timestep_z = namespace["_update_timestep_z"]
    _get_z_normalizer = namespace["_get_z_normalizer"]
    def __init__(self):
        self.num_train_timestep = 10
        self.z_ema_decay = .99
        self.z_ema_eps = 1e-6
        self.z_normalization_mode = "timestep_ema"
        self.z_ema = torch.ones(11)
        self.z_count = torch.zeros(11)
        self.z_global_ema = torch.ones(1)
        self.z_global_count = torch.zeros(1)

class ZInitializationTests(unittest.TestCase):
    def test_first_then_repeated_and_new_timestep(self):
        n = Normalizer()
        times = torch.tensor([[2, 2]])
        z = torch.tensor([[.2, .4]])
        torch.testing.assert_close(n._get_z_normalizer(z, times).flatten(), z.flatten())
        n._update_timestep_z(z, times)
        torch.testing.assert_close(n.z_ema[2], torch.tensor(.3))
        torch.testing.assert_close(n.z_global_ema, torch.tensor([.3]))
        n._update_timestep_z(torch.tensor([[.5, .5]]), times)
        torch.testing.assert_close(n.z_ema[2], torch.tensor(.302))
        torch.testing.assert_close(n.z_global_ema, torch.tensor([.302]))
        new_times = torch.tensor([[7, 7]])
        torch.testing.assert_close(n._get_z_normalizer(z, new_times).flatten(), torch.tensor([.302, .302]))
        n._update_timestep_z(torch.tensor([[.1, .1]]), new_times)
        torch.testing.assert_close(n.z_ema[7], torch.tensor(.1))
        torch.testing.assert_close(n.z_global_ema, torch.tensor([.29998]))
        self.assertEqual(n.z_count[2].item(), 4)
        self.assertEqual(n.z_count[7].item(), 2)
        self.assertEqual(n.z_global_count.item(), 6)
