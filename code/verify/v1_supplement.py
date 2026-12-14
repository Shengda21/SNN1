"""Independent clipping boundaries, nominal-data checks and E32 duplicate-column check."""
from v1_independent import *

def main():
    out={}
    p=np.linspace(-2,2,210).reshape(1,30,7)
    tests=[]
    for scale,expect in [(2.,1.),(-1.,0.),(.3,.3),(1.,1.)]:
        w,info=solve(p,p[0]*scale)
        assert abs(info['c']-expect)<1e-10 and abs(w['W1'][0]-expect)<1e-10
        tests.append({'target_scale':scale,'expected':expect,**info,'W1':w['W1'].tolist()})
    zero,zi=solve(np.zeros_like(p),p[0])
    tests.append({'case':'zero_prediction_degenerate','c':zi['c'],'q_cal':zi['q_cal'],'risk_difference':zi['cal_risks']['Wc']-zi['cal_risks']['W1']})
    out['analytic']=tests
    for platform,strong,rho in [('sim','sigmoid',.7),('sarcos','triangular',.5)]:
        X,Y,units,ym,ys,dc=data(platform);rr=[]
        for k in range(5):
            for kind,names in [('D-S',[f'ds_{strong}_s{k}_m{i}' for i in range(5)]),('D-M',[f'dm_{s}_s{k}' for s in SUR])]:
                p=np.stack([np.load(BASE/'runs25'/platform/m/'pred_cal_N.npy').astype(float) for m in names])
                if platform=='sim':
                    lim=np.array([87,87,87,87,12,12,12]);p=np.clip(p,(-lim-ym)/ys,(lim-ym)/ys)
                weights,info=solve(p,Y['cal'])
                rr.append({'seed':k,'kind':kind,**info})
        names=[f'dm_{s}_s0' for s in SUR if s!='ste']
        p=np.stack([np.load(BASE/'runs25'/platform/m/f'pred_cal_O1_{rho}.npy').astype(float) for m in names])
        if platform=='sim':p=np.clip(p,(-lim-ym)/ys,(lim-ym)/ys)
        w,inf=solve(p,Y['cal']);dup,di=solve(np.concatenate([p,p[:1]]),Y['cal'])
        out[platform]={'nominal':rr,'duplicate_column_cal_risk_differences':{r:di['cal_risks'][r]-inf['cal_risks'][r] for r in inf['cal_risks']}}
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2))
    print('analytic boundaries, nominal c clipping, duplicate-column checks complete')

if __name__=='__main__':main()
