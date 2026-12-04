"""One-off progress page for an already running experiment; exits with its process."""
from pathlib import Path
import argparse,csv,ctypes,datetime,html,json,time

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pid',type=int,required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parent/'results/water_mechanisms_20261203'
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x100000,False,args.pid)
    while True:
        active=bool(handle) and kernel.WaitForSingleObject(handle,0)==258
        done=(root/'verification.json').exists()
        protocol=json.loads((root/'protocol.json').read_text(encoding='utf8'))
        rows=[];finished=0
        for seed in protocol['seeds']:
            for group in protocol['groups']:
                stages=[]
                for stage,total in [('history',40),('joint',20)]:
                    folder=root/'runs'/f'seed_{seed}'/group/stage
                    if (folder/'done.json').exists():stages.append(f'{total}/{total} completed')
                    else:
                        paths=list(folder.glob('*/training_progress.csv'))
                        try:
                            with paths[0].open(encoding='utf8') as f:records=list(csv.DictReader(f))
                            stages.append(f'{records[-1]["epoch"]}/{total} running')
                        except (IndexError,KeyError,OSError):stages.append('pending')
                if stages[-1].endswith('completed'):finished+=1
                rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [seed,group,*stages])+'</tr>')
        state='已完成' if done else '正在训练' if active else '进程已结束，请检查日志（未生成完整结果）'
        body=f'<meta charset="utf-8"><meta http-equiv="refresh" content="30"><style>body{{font:16px Arial;max-width:1100px;margin:30px auto}}td,th{{padding:7px;border-bottom:1px solid #ddd}}</style><h1>污水完整机制实验：{state}</h1><p>已完成 {finished}/55 组两阶段历史训练。更新时间：{datetime.datetime.now():%Y-%m-%d %H:%M:%S}</p>'
        body+='<p>种子42–46；当前预训练80轮；冻结历史训练40轮＋联合微调20轮。全部模型完成后统一测试并生成统计结果。</p>'
        if done:body+='<p><a href="report.html">查看最终对比、消融及统计结果</a></p>'
        body+='<table><tr><th>Seed</th><th>Configuration</th><th>Frozen history</th><th>Joint training</th></tr>'+''.join(rows)+'</table>'
        (root/'progress.html').write_text(body,encoding='utf8')
        if done or not active:break
        time.sleep(30)
    if handle:kernel.CloseHandle(handle)

if __name__=='__main__':main()
