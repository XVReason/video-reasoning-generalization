"""Native O-56 matrix shape mapping, independent of Blender."""
def expected_shapes(P):
    sample=int(P['sample'])
    return ['cross','circle','square'] if sample==1 else [['circle','triangle','diamond','square'][[0,2,3,4].index(sample)]]*3
