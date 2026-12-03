import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from process_cleanup import stop_process_trees


class CleanupTest(unittest.TestCase):
    def test_detached_child_ignoring_signals_is_reaped_without_touching_other_process(self):
        with tempfile.TemporaryDirectory() as folder:
            ready=Path(folder)/'ready'
            child_code="import signal,time,pathlib;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);pathlib.Path(%r).touch();time.sleep(60)" % str(ready)
            parent_code="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',%r],start_new_session=True);time.sleep(60)" % child_code
            parent=subprocess.Popen([sys.executable,'-c',parent_code],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
            try:
                end=time.monotonic()+5
                while not ready.exists() and time.monotonic()<end:time.sleep(.02)
                self.assertTrue(ready.exists())
                result=stop_process_trees([('parent',parent)],.3,.3,2.)
                self.assertEqual(result,{'remaining_pids':[],'errors':[]})
                self.assertIsNotNone(parent.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                stop_process_trees([('parent',parent)],.1,.1,1.)
                unrelated.terminate();unrelated.wait(timeout=3)

if __name__=='__main__':unittest.main()
