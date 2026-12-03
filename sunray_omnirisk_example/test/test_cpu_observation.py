"""Compare CPU observation preparation against the production tensor transform."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'omnirisk'))
from policy.state_transform import StateTransform
from inference_inputs import upload_policy_inputs, forward_with_contiguous_inputs

class ObservationTest(unittest.TestCase):
    def test_cpu_matches_tensor_for_random_and_zero_states(self):
        transform=StateTransform()
        device=transform.lattice_primitive.getRotation().device
        rng=np.random.RandomState(17)
        for batch in (1, 4):
            for values in (np.zeros((batch,9),np.float32),rng.randn(batch,9).astype(np.float32)):
                expected=transform.prepare_input(torch.from_numpy(values).to(device)).cpu().numpy()
                actual=transform.prepare_input_cpu(values)
                np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)
                self.assertTrue(actual.flags.c_contiguous)
    def test_cached_endstates_match_tensor_transform_and_runtime_scaling(self):
        transform=StateTransform(); lattice=transform.lattice_primitive
        values=np.random.RandomState(18).uniform(-1,1,(1,9,lattice.vertical_num,lattice.horizon_num)).astype(np.float32)
        device=lattice.getRotation().device
        expected=transform.pred_to_endstate(torch.from_numpy(values).to(device)).cpu().numpy().reshape(9,-1).T
        raw=values.reshape(9,-1).T
        actual=transform.pred_to_endstate_cpu(raw,transform.lattice_reorder)
        np.testing.assert_allclose(actual,expected,rtol=3e-6,atol=3e-6)
        scaled=transform.pred_to_endstate_cpu(raw,transform.lattice_reorder,
            lattice.radio_range*.4,lattice.vel_max*.5,lattice.acc_max*.6)
        np.testing.assert_allclose(scaled,expected*np.array([.4]*3+[.5]*3+[.6]*3),rtol=3e-6,atol=3e-6)
        single=transform.pred_to_endstate_cpu(raw[5:6],int(transform.lattice_reorder[5]))
        np.testing.assert_allclose(single,expected[5:6],rtol=3e-6,atol=3e-6)

    def test_single_upload_preserves_values_and_disjoint_contiguous_buffers(self):
        arrays=[np.random.RandomState(i).randn(*shape).astype(np.float32) for i,shape in enumerate(
            [(1,1,96,384),(1,1,96,384),(1,3,96,384),(1,9,3,12)])]
        device='cuda' if torch.cuda.is_available() else 'cpu'
        inputs=upload_policy_inputs(arrays,device)
        for actual,expected in zip(inputs,arrays):
            self.assertTrue(actual.is_contiguous())
            np.testing.assert_array_equal(actual.cpu().numpy(),expected)
        self.assertEqual(len({value.data_ptr() for value in inputs}),4)
        original_mask=inputs[1].clone();inputs[0].zero_()
        torch.testing.assert_close(inputs[1],original_mask)
        self.assertEqual(len(forward_with_contiguous_inputs(lambda *a:a,*inputs)),4)

if __name__=='__main__':unittest.main()
