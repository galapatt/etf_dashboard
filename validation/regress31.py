"""Run the complete offline suite and preserve a minimal machine-readable test ledger."""
import json
import unittest
from pathlib import Path


class Ledger(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rows=[]

    def addSuccess(self,test):
        super().addSuccess(test)
        name=test.id().split(".")
        self.rows.append(dict(Module=name[-3],Group=name[-2],Check=name[-1],Result="Passed"))


if __name__=="__main__":
    suite=unittest.defaultTestLoader.discover("tests")
    result=unittest.TextTestRunner(resultclass=Ledger).run(suite)
    if not result.wasSuccessful() or result.skipped or len(result.rows)!=result.testsRun:
        raise SystemExit(1)
    Path("validation/regression31.json").write_text(json.dumps(result.rows,indent=2)+"\n",encoding="utf8")
