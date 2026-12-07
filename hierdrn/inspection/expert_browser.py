"""Dataset listening app: audio/reference/expert labels only, no run bundle."""
import argparse
from pathlib import Path
from http.server import ThreadingHTTPServer
from .viewer import InspectionStore, DEFAULT_DATA, DEFAULT_ALIGNMENT, make_handler


class ExpertStore(InspectionStore):
    def __init__(self,dataset_root=DEFAULT_DATA,*,alignments=DEFAULT_ALIGNMENT):
        super().__init__(dataset_root,alignments=alignments,include_all=True)

    def meta(self):
        return dict(schema='expert_audio_browser_v1',n_utterances=len(self.ids),n_words=len(self.catalog_rows),
                    content='original_audio_reference_and_human_annotations_only')

    def catalog(self,query='',task='accuracy',target=None,offset=0,limit=200):
        result=super().catalog(query,task,target,offset,limit)
        result['rows']=[{k:v for k,v in r.items() if k not in ('predictions','error')} for r in result['rows']]
        return result

    def utterance(self,uid):
        result=dict(super().utterance(uid))
        for key in ('original_partition','prediction_scope','checkpoint_epoch'):result.pop(key,None)
        result['words']=[{k:v for k,v in w.items() if k not in ('predictions','errors')} for w in result['words']]
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path,default=DEFAULT_DATA)
    p.add_argument('--alignments',type=Path,default=DEFAULT_ALIGNMENT)
    p.add_argument('--port',type=int,default=8766)
    p.add_argument('--open-browser',action='store_true')
    args=p.parse_args();store=ExpertStore(args.dataset_root,alignments=args.alignments)
    routes={'/':('expert.html','text/html'),'/expert.js':('expert.js','text/javascript'),'/viewer.css':('viewer.css','text/css')}
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(store,static_routes=routes))
    url=f'http://127.0.0.1:{server.server_port}'
    print(f'Expert audio browser: {url} | {len(store.ids)} utterances | No model loaded',flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
