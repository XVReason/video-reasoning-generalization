import math


def profile(shape):
    if shape=='rectangle':return [[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],[]
    if shape=='diamond':return [[0,-.5],[.5,0],[0,.5],[-.5,0]],[]
    if shape=='chevron':return [[-.5,-.12],[-.19,-.5],[0,-.29],[.19,-.5],[.5,-.12],[0,.5]],[]
    if shape in ('ellipse','crescent'):
        outside=[[.5*math.cos(t*math.tau/128),.5*math.sin(t*math.tau/128)] for t in range(128)]
        holes=[[[26/164+(56/164)*math.cos(t*math.tau/128),(56/164)*math.sin(t*math.tau/128)] for t in range(128)]] if shape=='crescent' else []
        return outside,holes
    n=10 if shape=='star' else 6
    points=[]
    for j in range(n):
        a=-math.pi/2+j*math.tau/n if shape=='star' else j*math.tau/n
        radius=.43 if shape=='star' and j%2 else 1
        points.append([radius*math.cos(a),radius*math.sin(a)])
    for k in (0,1):
        lo=min(p[k] for p in points);hi=max(p[k] for p in points)
        for p in points:p[k]=(p[k]-(hi+lo)/2)/(hi-lo)
    return points,[]


def shapes(family,sample):
    if family=='O-13':return [('hexagon','diamond'),('rectangle','crescent'),('crescent','chevron'),('star','diamond'),('hexagon','ellipse')][int(sample)]
    return [('hexagon','diamond'),('ellipse','rectangle'),('crescent','chevron'),('star','diamond'),('hexagon','ellipse')][int(sample)]


def styles(family,sample):
    if family=='O-13':
        a,c=[(3,1),(1,3),(3,1),(3,'filled'),(1,'filled')][int(sample)]
        return [a,c,c]
    return [('filled','filled',1),(1,1,3),(3,1,'filled'),(1,1,3),('filled','filled',1)][int(sample)]


def inset(points,amount):
    # Each closed loop contracts about its own centre, including offset circles.
    center=[(min(p[k] for p in points)+max(p[k] for p in points))/2 for k in (0,1)]
    return [[center[k]+(p[k]-center[k])*amount for k in (0,1)] for p in points]
