"""Start the full-body exercise-quality workbench on a free local port."""
from pathlib import Path
import os
import socket
import sys
import threading
import webbrowser

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runtime/cache/matplotlib'))
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf8',errors='replace')


def main():
    from app import app
    from werkzeug.serving import make_server
    from threadpoolctl import threadpool_limits
    missing=[s for s in ['code/data/processed.npz','code/results/studies.json',
        'code/models/6_qda.pkl','code/web/vendor/pose_landmarker_full.task'] if not (ROOT/s).exists()]
    if missing:raise RuntimeError('请完整解压项目，缺少：'+', '.join(missing))
    if '--check' in sys.argv:
        import numpy,flask
        print('运行环境与必要文件可用。Python',sys.version.split()[0],'NumPy',numpy.__version__)
        return
    server=None
    for port in range(8880,8890):
        with socket.socket() as probe:
            try:probe.bind(('127.0.0.1',port))
            except OSError:continue
        try:server=make_server('127.0.0.1',port,app,threaded=True);break
        except (OSError,SystemExit):continue
    if server is None:raise RuntimeError('8880—8889端口均不可用，请关闭旧实验服务后再启动')
    url=f'http://127.0.0.1:{server.server_port}'
    print('全身动作质量识别\n'+url+'\n请使用Chrome或Edge；使用期间保留此窗口，结束时按Ctrl+C。',flush=True)
    opener=threading.Timer(.8,webbrowser.open,args=(url,));opener.daemon=True
    if '--no-browser' not in sys.argv:opener.start()
    try:
        with threadpool_limits(2):server.serve_forever()
    except KeyboardInterrupt:print('\n服务已停止。')
    finally:opener.cancel();server.server_close()


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
