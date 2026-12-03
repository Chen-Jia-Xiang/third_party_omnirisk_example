import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from sunray_omnirisk.geometry import interpolate_state,register_points,register_timed_points,swept_clearance,trajectory_feasible,polynomial_norm_max

class GeometryTests(unittest.TestCase):
    def test_deskew_stationary_wall_during_translation_and_rotation(self):
        times=np.linspace(100.,100.1,11)
        samples=[(t,np.array([2*(t-100),0,0]),Rotation.from_euler('z',3*(t-100)).as_quat(),np.zeros(3),np.zeros(3)) for t in times]
        stamps=np.linspace(100.,100.1,101)
        world=np.column_stack((np.full(101,4.),np.linspace(-1,1,101),np.ones(101)))
        offset=np.array([.1,-.05,.03]);rotation=Rotation.from_euler('xyz',[.1,.2,.3])
        raw=[]
        for stamp,point in zip(stamps,world):
            p,q,_,_=interpolate_state(samples,stamp)
            raw.append(rotation.inv().apply(Rotation.from_quat(q).inv().apply(point-p)-offset))
        np.testing.assert_allclose(register_timed_points(raw,stamps,samples,offset,rotation),world,atol=1e-10)
        # Treating the entire scan as its end pose produces visible wall distortion.
        p,q,_,_=samples[-1][1:]
        self.assertGreater(np.linalg.norm(register_points(raw,p,q,offset,rotation)[0]-world[0]),.5)

    def test_deskew_rejects_missing_history_and_internal_gap(self):
        samples=[(t,np.zeros(3),Rotation.from_quat([0.,0.,0.,1.]).as_quat(),np.zeros(3),np.zeros(3)) for t in [1.,1.01,1.1,1.11]]
        for stamp in [.99,1.12,1.05]:
            with self.assertRaises(ValueError):
                register_timed_points([[1,0,0]],[stamp],samples,np.zeros(3),Rotation.from_quat([0.,0.,0.,1.]))
    def test_nonidentity_pose_and_lidar_extrinsic(self):
        q=Rotation.from_euler('z',90,degrees=True).as_quat()
        points=register_points(np.array([[2.,0,0]]),np.array([10.,3,1]),q,np.array([1.,0,0]),Rotation.from_quat([0.,0.,0.,1.]))
        np.testing.assert_allclose(points,[[10.,6,1]],atol=1e-12)
    def test_interpolation_rotation_and_no_extrapolation(self):
        a=(1.,np.zeros(3),Rotation.from_quat([0.,0.,0.,1.]).as_quat(),np.zeros(3),np.zeros(3))
        b=(1.04,np.ones(3),Rotation.from_euler('z',90,degrees=True).as_quat(),np.ones(3),np.zeros(3))
        p,q,v,w=interpolate_state([a,b],1.02)
        np.testing.assert_allclose(p,[.5]*3)
        np.testing.assert_allclose(Rotation.from_quat(q).as_euler('xyz',degrees=True),[0,0,45],atol=1e-10)
        for t in (.99,1.05):
            with self.assertRaises(ValueError):interpolate_state([a,b],t)
        with self.assertRaises(ValueError):interpolate_state([a,b],1.02,.01)
    def test_swept_collision_between_samples(self):
        self.assertAlmostEqual(swept_clearance(np.array([-2.,0,0]),np.array([2.,0,0]),np.zeros(3),np.zeros(3),.4),-.4)
    def test_endpoint_limits_do_not_hide_interior_peak(self):
        # Position 3t^2-2t^3 has zero endpoint velocity but peak velocity 1.5.
        c=np.array([[0,0,3,-2,0,0],[0]*6,[0]*6],dtype=float)
        self.assertAlmostEqual(polynomial_norm_max(c,1.,1),1.5)
        self.assertFalse(trajectory_feasible(c,1.,1.,7.))
        self.assertTrue(trajectory_feasible(c,1.,2.,7.))
        c[0,1]=np.nan
        self.assertFalse(trajectory_feasible(c,1.,2.,7.))
    def test_norm_not_individual_axes(self):
        c=np.array([[0,1,0,0,0,0]]*3,dtype=float)
        self.assertFalse(trajectory_feasible(c,1.,1.5,1.))

if __name__=='__main__':unittest.main()
