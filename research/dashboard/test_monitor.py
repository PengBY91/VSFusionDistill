"""State and measurement semantics that must remain correct during live polling."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from monitor import build_view,config_from_text,parsed_scalars,sample_rows,collect_files,Monitor,run_timing,order_history,REMOTE_RUN,CAMERA_L_RUN,remote_run_path,repartition_results
from import_history import scan_sessions,combine_sessions
from import_legacy_results import scan_results,metric_rows
from legacy_results import associated_results
from combination_probe import collect as collect_combinations


class CombinationProbeTests(unittest.TestCase):
    def test_inflight_scores_stay_separate_from_final_and_seed_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            queue, tc, ab = (base / part for part in ('queue', 'tc', 'ab'))
            queue.mkdir()
            state = dict(status='running', phase='seed0-wave3', seed0={
                'a-flip':'completed','c-flip':'completed','f':'training','f-flip':'queued'},
                seed1={'c-flip':'completed'})
            (queue / 'queue-status.json').write_text(json.dumps(state))

            def record(root, score, epoch=50):
                train = root / 'train'
                node = train / f'monitor_val_actual_raw_epoch{epoch:03d}'
                node.mkdir(parents=True)
                pooled = dict(mAP=score, AP50=.9, AP75=.7)
                status = dict(status='completed' if epoch == 50 else 'training',
                              updates=332*epoch, completed_epochs=epoch, val_pooled=pooled)
                (train / 'status.json').write_text(json.dumps(status))
                (node / 'metrics.json').write_text(json.dumps(dict(pooled=pooled, counts=dict(images=885, gt=885))))

            record(ab / 'a', .588)
            record(ab / 'b', .608)
            record(queue / 'seed-0/a-flip', .651)
            record(queue / 'seed-0/c-flip', .643)
            record(queue / 'seed-0/f', .571, epoch=20)
            record(queue / 'seed-1/c-flip', .650)
            snapshot = collect_combinations(queue, tc, ab)
            seed0 = {group['name']:group for group in snapshot['seeds']['0']}
            seed1 = {group['name']:group for group in snapshot['seeds']['1']}
            self.assertEqual(seed0['a-flip']['deltas'], {})
            self.assertEqual(list(seed0['c-flip']['deltas']), ['a-flip'])
            self.assertAlmostEqual(seed0['c-flip']['deltas']['a-flip']['mAP'], -.008)
            self.assertTrue(seed0['c-flip']['sonar_mirror'])
            self.assertFalse(seed0['b']['sonar_mirror'])
            self.assertEqual(list(seed0['b']['deltas']), ['a'])
            self.assertAlmostEqual(seed0['b']['deltas']['a']['mAP'], .020)
            self.assertEqual(seed0['f']['latest']['epoch'], 20)
            self.assertIsNone(seed0['f']['final'])
            self.assertIsNone(seed0['f-flip']['latest'])
            self.assertEqual(seed1['c-flip']['deltas'], {})

class StateTests(unittest.TestCase):
    def test_fifty_epoch_final_artifacts_are_recognized(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);train=base/'train';train.mkdir()
            (train/'status.json').write_text(json.dumps(dict(epochs=50,status='completed')))
            metrics=train/'val_actual_raw_epoch50';metrics.mkdir()
            (metrics/'metrics.json').write_text(json.dumps(dict(pooled=dict(mAP=.5))))
            for name in ['epoch_50.pth','raw_epoch_50.pth','ema_epoch_50.pth']:
                (train/name).touch()
            raw=collect_files(base)
            self.assertTrue(raw['final_checkpoint_present'] and raw['raw_export_present'] and raw['ema_export_present'])
            self.assertEqual(raw['results'][0]['epoch'],50)
            self.assertTrue(raw['results'][0]['final'])

    def setUp(self):
        self.raw=dict(status=dict(status='training',epochs=200,steps_per_epoch=518,total_updates=103600,seed=0),
            captured_at=1000,log_age=2,last=dict(iter=1056,epoch=3,loss=0.,time=.2),speed=.2,rows=[],results=[],
            config_text='model=dict(camera_head=None,sonar_backbone=dict(widen_factor=0.5))')
        self.identity=dict(id='sonar_student',title='student',scope='current',connected=True)
    def view(self):return build_view(self.raw,self.identity,now=1001)
    def test_exact_budget_and_nonstandard_logging_stride(self):
        p=self.view()['progress'];self.assertEqual(p['current'],1056);self.assertEqual(p['in_epoch'],20)
        self.assertEqual(p['total'],103600);self.assertAlmostEqual(p['eta_seconds'],(103600-1056)*.2)
    def test_zero_is_a_value(self):
        d=self.view();self.assertEqual(d['last']['loss'],0);self.assertEqual(d['configuration']['seed'],0)
    def test_missing_budget_stays_unknown(self):
        self.raw['status']={'status':'training'};p=self.view()['progress'];self.assertIsNone(p['percent']);self.assertIsNone(p['total'])
    def test_disconnected_retains_progress_hides_eta(self):
        self.identity['connected']=False;d=self.view();self.assertEqual(d['state'],'offline')
        self.assertEqual(d['progress']['current'],1056);self.assertIsNone(d['progress']['eta_seconds'])
    def test_expired_snapshot_is_not_live(self):
        self.raw['captured_at']=900;self.assertEqual(self.view()['state'],'offline')
    def test_stale_log_is_not_proof_of_stopping(self):
        self.raw['log_age']=190;d=self.view();self.assertEqual(d['state'],'stale');self.assertIsNone(d['progress']['eta_seconds'])
    def test_completed_does_not_turn_into_stopped_or_invent_100pct(self):
        self.raw['status']['status']='completed';self.raw['log_age']=10000
        d=self.view();self.assertEqual(d['state'],'completed');self.assertLess(d['progress']['percent'],100)
    def test_migrated_attempt_remains_stopped(self):
        self.raw['status']['status']='stopped_deployed_to5090';self.assertEqual(self.view()['state'],'stopped')
    def test_nonfinite_values_remain_visible_as_an_alert(self):
        self.raw['last']['loss']=float('nan');d=self.view();self.assertEqual(d['state'],'attention');self.assertIsNone(d['last']['loss'])
    def test_failed_launcher_cannot_be_called_training(self):
        self.raw['launch']={'status':'failed'};self.assertEqual(self.view()['state'],'failed')
    def test_cached_remote_startup_has_a_single_connection_error(self):
        self.identity.update(connected=False,error='waiting for reconnect')
        d=self.view();self.assertEqual(d['state'],'offline');self.assertEqual(d['error'],'waiting for reconnect')

class SourceTests(unittest.TestCase):
    def test_resume_uses_flat_layout_and_the_same_groups_epoch10_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root/'resume-ab/b'
            scalars = base/'20261124_182509/vis_data'
            scalars.mkdir(parents=True)
            (root/'data').mkdir()
            (root/'data/dataset-freeze.json').write_text('{"counts":{"train":3872,"val":1045}}')
            (base/'resolved_config.py').write_text('train_dataloader=dict(batch_size=8)')
            (base/'status.json').write_text('{"status":"training","epochs":50,"resumed_updates":4840}')
            (base.parent/'b.log').write_text('resumed epoch: 10, iter: 4840')
            (scalars/'scalars.json').write_text('{"loss":1.2,"epoch":11,"iter":4860,"time":0.2}')
            for path, score in [(root/'early-ab/b/monitor_val_actual_raw_epoch010', .61),
                                (base/'monitor_val_actual_raw_epoch050', .65)]:
                path.mkdir(parents=True)
                (path/'metrics.json').write_text(json.dumps({'pooled':{'mAP':score}}))
            view = build_view(collect_files(base,flat=True),dict(id='recording_resume_b'))
            self.assertEqual(view['progress']['total'],24200)
            self.assertEqual(view['progress']['in_epoch'],20)
            self.assertEqual(view['configuration']['val_images'],1045)
            self.assertEqual([result['epoch'] for result in view['results']],[10,50])
            self.assertEqual(view['results'][0]['metrics']['pooled']['mAP'],.61)
            self.assertFalse(view['latest_val']['final'])
            (base/'status.json').write_text(
                '{"status":"completed","epochs":50,"completed_epochs":50,"updates":24200,"raw_sha256":"verified"}')
            (base/'epoch_50.pth').touch()
            (base/'raw_epoch_50.pth').touch()
            completed = build_view(collect_files(base,flat=True),dict(id='recording_resume_b'))
            self.assertTrue(completed['latest_val']['final'])
            self.assertEqual(completed['progress']['current'],24200)
            self.assertEqual(completed['progress']['in_epoch'],484)

    def test_sonar_baseline_uses_manifest_counts_and_verified_final_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            result=base/'train/monitor_val_actual_raw_epoch050'
            result.mkdir(parents=True)
            (base/'data').mkdir()
            (base/'data/dataset-freeze.json').write_text(
                '{"counts":{"train":4787,"val":445},"dataset_sha256":"frozen"}')
            status={'status':'training','epochs':50,'total_updates':29950}
            status_path=base/'train/status.json'
            status_path.write_text(json.dumps(status))
            pooled={'mAP':.6,'AR100':.7}
            (result/'metrics.json').write_text(json.dumps({'pooled':pooled}))
            raw=collect_files(base)
            self.assertFalse(raw['results'][0]['final'])
            status_path.write_text(json.dumps(dict(status,status='completed',val_pooled=pooled)))
            view=build_view(collect_files(base),dict(id='sonar_student',connected=True))
            self.assertEqual(view['progress']['steps_per_epoch'],599)
            self.assertEqual(view['configuration']['train_images'],4787)
            self.assertEqual(view['configuration']['val_images'],445)
            self.assertEqual(view['configuration']['dataset_sha256'],'frozen')
            self.assertTrue(view['results'][0]['final'])

    def test_scene_summary_and_final_raw_monitor_are_collected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'run'
            result=base/'train/monitor_val_actual_raw_epoch050'
            result.mkdir(parents=True)
            val={'per_scene':{'class|floor|flyby':{'metrics':{'mAP':.4}}},
                 'lowest_AP_scene':'class|floor|flyby','lowest_AP':.4}
            (base/'train/status.json').write_text(json.dumps(
                {'status':'completed','epochs':50,'val_scene_metrics':val}))
            (result/'metrics.json').write_text(json.dumps({'pooled':{'mAP':.6}}))
            (result/'scene-metrics.json').write_text(json.dumps(val))
            (base.parent/'data').mkdir()
            (base.parent/'data/dataset-freeze.json').write_text('{"source_manifest_sha256":"confirmed"}')
            collected=collect_files(base)
            self.assertEqual(collected['freeze']['source_manifest_sha256'],'confirmed')
            self.assertTrue(collected['results'][0]['final'])
            self.assertEqual(collected['results'][0]['metrics']['per_scene'],val['per_scene'])
            self.assertEqual(collected['results'][0]['metrics']['pooled']['mAP'],.6)

    def test_partial_scalars_do_not_drop_valid_records(self):
        rows=parsed_scalars('{"iter":20,"loss":0}\n{"epoch":1,"bbox_mAP":0.5}\n{"iter":')
        self.assertEqual(rows,[{'iter':20,'loss':0}])
    def test_downsampling_preserves_the_latest_measurement(self):
        rows=[{'iter':i} for i in range(10000)];sample=sample_rows(rows)
        self.assertLessEqual(len(sample),700);self.assertEqual(sample[0],rows[0]);self.assertEqual(sample[-1],rows[-1])
    def test_configuration_is_parsed_without_execution(self):
        cfg=config_from_text("seed=0\nmodel=dict(camera_head=None, nested={'sonar': dict(width=0.5)})\nx=__import__('os').getcwd()")
        self.assertEqual(cfg['seed'],0);self.assertEqual(cfg['model']['nested']['sonar']['width'],.5);self.assertNotIn('x',cfg)
    def test_only_explicit_actual_raw_val_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);train=base/'train';train.mkdir();(train/'status.json').write_text('{"status":"training"}')
            for name in ['monitor_val_actual_raw_epoch010','val_actual_raw_epoch200','val_raw_epoch200','test_actual_raw_epoch200','val_ema_epoch200']:
                folder=train/name;folder.mkdir();(folder/'metrics.json').write_text(json.dumps({'pooled':{'mAP':0}}))
            raw=collect_files(base);self.assertEqual(len(raw['results']),2)
            self.assertTrue(all(v['split']=='val' and v['kind']=='actual_raw' for v in raw['results']))
            self.assertEqual(raw['results'][0]['metrics']['pooled']['mAP'],0)
    def test_service_data_outage_applies_to_overview_and_detail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'dashboard').mkdir();m=Monitor(root,remote=False)
            m.items['sonar_student']=dict(id='sonar_student',scope='current',state='training',observed_at=1,progress={'eta_seconds':20})
            self.assertEqual(m.detail('sonar_student')['state'],'offline')
            self.assertEqual(next(v for v in m.overview()['current'] if v['id']=='sonar_student')['state'],'offline')
            self.assertIsNone(m.detail('not-a-known-run'))
    def test_restart_can_load_a_remote_cache_before_ssh_connects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'dashboard/cache';cache.mkdir(parents=True)
            (cache/f'remote-{REMOTE_RUN}.json').write_text(json.dumps({'status':{'status':'training'},'captured_at':1,'run_path':remote_run_path(REMOTE_RUN)}))
            monitor=Monitor(root);self.assertEqual(monitor.detail('camera_teacher')['state'],'offline')

    def test_camera_scale_keeps_l_cache_and_m_val445_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'dashboard/cache';cache.mkdir(parents=True)
            path=remote_run_path(CAMERA_L_RUN)
            self.assertTrue(path.endswith('/runs/camera_scale_4787/l'))
            (cache/f'remote-{CAMERA_L_RUN}.json').write_text(json.dumps(
                {'status':{'name':CAMERA_L_RUN,'status':'training'},'captured_at':1,'run_path':path}))
            m_val=root/'runs'/REMOTE_RUN/'bomb-val-test-swap'
            m_val.mkdir(parents=True)
            (m_val/'val-metrics.json').write_text('{"pooled":{"mAP":0.9657}}')
            monitor=Monitor(root)
            overview=monitor.overview()
            self.assertEqual(monitor.detail('camera_l')['experiment_name'],CAMERA_L_RUN)
            self.assertEqual(overview['camera_scale_m_val445']['mAP'],.9657)
            self.assertEqual([v['id'] for v in overview['current']],
                             ['sonar_2655_t','sonar_2655_c','sonar_2655_a','sonar_2655_b','recording_half_a','recording_half_b',
                              'recording_resume_a','recording_resume_b','recording_a','recording_b','recording_teacher',
                              'kd_clear','kd_blur','camera_teacher','sonar_student','camera_s','camera_l'])
            self.assertTrue(remote_run_path('recording-repartition-5890/student-b').endswith('/runs/recording-repartition-5890/student-b'))

    def test_usable_camera_baseline_requires_both_final_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'dashboard').mkdir()
            baseline=root/'runs'/REMOTE_RUN/'bomb-val-test-swap'
            baseline.mkdir(parents=True)
            val={'pooled':{'mAP':.9657},'per_class':{}}
            test={'pooled':{'mAP':.9546},'per_class':{}}
            (baseline/'val-metrics.json').write_text(json.dumps(val))
            monitor=Monitor(root,remote=False)
            monitor.items['camera_teacher']=dict(id='camera_teacher',scope='current',
                state='completed',experiment_name=REMOTE_RUN,latest_val={'metrics':{'pooled':{'mAP':.9650}}})
            self.assertNotIn('camera_teacher_baseline',monitor.detail('camera_teacher'))
            (baseline/'test-metrics.json').write_text(json.dumps(test))
            entry=next(v for v in monitor.overview()['current'] if v['id']=='camera_teacher')
            self.assertEqual(entry['latest_val']['metrics']['pooled']['mAP'],.9650)
            self.assertEqual(entry['camera_teacher_baseline'],dict(epoch=50,val445=val,test608=test))

class HistoryTests(unittest.TestCase):
    def test_imported_history_does_not_expire_into_a_connection_failure(self):
        raw=dict(status={'status':'archived'},captured_at=1,results=[],rows=[])
        view=build_view(raw,dict(id='old',scope='history',connected=True),now=10000)
        self.assertEqual(view['state'],'archived');self.assertIsNone(view['progress']['eta_seconds'])
    def test_legacy_sessions_keep_restarts_and_skip_evaluation_only_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for run,session,content in [('run','20261101_120000','{"iter":10,"epoch":1,"loss":1}'),
                ('run','20261102_120000','{"iter":20,"epoch":2,"loss":0.5}'),
                ('eval_val','20261102_130000','{"iter":10,"loss":1}'),
                ('metrics_only','20261102_140000','{"epoch":2,"bbox_mAP":0.5}')]:
                folder=root/run/session/'vis_data';folder.mkdir(parents=True)
                (folder/'scalars.json').write_text(content)
            result=scan_sessions([str(root)],'local')
            self.assertEqual(len(result['records']),2)
            self.assertEqual(len(result['skipped_without_training_rows']),1)
            self.assertEqual({r['session'] for r in result['records']},{'20261101_120000','20261102_120000'})
            self.assertTrue(all(r['raw']['status']['status']=='archived' and not r['raw']['results'] for r in result['records']))
    def test_mirrors_deduplicate_but_different_content_and_hosts_remain(self):
        sample=dict(host='5090',name='r2',session='20261101_120000',scalar_sha256='abc',root='mirror',raw={'run_path':'mirror/r2'})
        remote=dict(sample,name='repro/r2',root='/root/wzl',raw={'run_path':'/root/wzl/repro/r2'})
        records=combine_sessions([sample,remote,dict(sample,scalar_sha256='other'),dict(sample,host='local')])
        self.assertEqual(len(records),3)
        self.assertEqual(records[0]['raw']['run_path'],'/root/wzl/repro/r2')
        self.assertEqual(records[0]['mirrors'],['mirror/r2'])
    def test_recorded_start_precedes_session_fallback_and_respects_timezone(self):
        recorded=run_timing({'training_started_at':'2026-11-14T09:50:04+00:00'},'20261114_174928')
        expected=run_timing({},'20261114_175004')
        self.assertEqual(recorded['started_at'],expected['started_at'])
        self.assertEqual(recorded['start_source'],'training_started_at')
        self.assertIsNone(recorded['ended_at'])
    def test_history_order_and_numbers_follow_time_not_names(self):
        views=[{'id':'a-new','timing':{'started_at':300}}, {'id':'z-old','timing':{'started_at':100}},
               {'id':'b-same','timing':{'started_at':300}}, {'id':'unknown','timing':{'started_at':None}}]
        ordered=order_history(views)
        self.assertEqual([v['id'] for v in ordered],['b-same','a-new','z-old','unknown'])
        self.assertEqual([v.get('history_number') for v in ordered],[3,2,1,None])
        self.assertEqual([v['id'] for v in order_history(list(reversed(views)))],[v['id'] for v in ordered])
    def test_invalid_times_remain_unknown_and_end_requires_a_record(self):
        timing=run_timing({'training_started_at':'bad','completed_at':'2026-11-14T10:00:00Z'},None)
        self.assertIsNone(timing['started_at']);self.assertIsNotNone(timing['ended_at'])
        self.assertIsNone(run_timing({},None)['ended_at'])

class RepartitionResultTests(unittest.TestCase):
    def test_only_independently_computed_metrics_are_exposed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'runs'/'recording-repartition-5890'/'evaluation'
            val=base/'val-a';val.mkdir(parents=True)
            (val/'metrics.json').write_text(json.dumps(dict(
                pooled={'mAP':.59,'AP50':.90,'AP75':.63},
                per_class={'mortar_shell':{'mAP':.4,'AP50':.79,'AP75':.31,'AR100':.5}},
                counts={'images':1045},generated_at='now',same_scene_development_comparison=True)))
            empty=base/'test-a';empty.mkdir()
            (empty/'metrics.json').write_text(json.dumps({'pooled':{},'per_class':{}}))
            out=repartition_results(tmp)
            self.assertEqual(set(out),{'a'});self.assertEqual(set(out['a']),{'val'})
            self.assertEqual(out['a']['val']['pooled']['mAP'],.59)
            self.assertEqual(out['a']['val']['per_class']['mortar_shell'],
                {'mAP':.4,'AP50':.79,'AP75':.31})
            self.assertEqual(out['a']['val']['counts'],{'images':1045})

class LegacyResultTests(unittest.TestCase):
    def test_metric_names_and_gt_levels_stay_distinct(self):
        rows=metric_rows([{'branch':'sonar','gt':'blob','level':'d0','AP':0,'AR@100':.5},
            {'branch':'sonar','gt':'all','level':'d1','AP':.2,'AR':.3,'AP75':-1}])
        self.assertEqual(rows[0]['metrics'],{'AP':0,'AR@100':.5})
        self.assertEqual(rows[0]['gt'],'blob');self.assertEqual(rows[1]['level'],'d1')
        self.assertIn('AR (口径未记)',rows[1]['metrics']);self.assertIsNone(rows[1]['metrics']['AP75'])
        self.assertNotIn('AR@1',rows[1]['metrics'])
    def test_summary_import_skips_test_and_does_not_execute_or_load_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'work_dirs';root.mkdir()
            for name in ['run/eval_val_id','run/eval_val','run/eval_train','run/eval_test']:
                folder=root/name;folder.mkdir(parents=True)
                (folder/'ap_summary.json').write_text('[{"AP":0,"branch":"camera"}]')
                (folder/'checkpoint.pth').write_text('never load')
            rows=scan_results([str(root)],'local')
            self.assertEqual({r['split'] for r in rows},{'val_id','val','train'})
            self.assertTrue(all(r['run_path']==str(root/'run') for r in rows))
            self.assertTrue(all(r['weight']=='raw/EMA 未核实' for r in rows))
    def test_result_links_use_exact_source_paths_and_keep_run_level_scope(self):
        catalog={'artifacts':[{'run_path':'/root/work_dirs/run','rows':[1]},
            {'run_path':'/root/work_dirs/run_extra','rows':[2]}, {'run_path':None,'rows':[3]}]}
        linked=associated_results({'run_path':'mirror/run','mirrors':['/root/work_dirs/run']},catalog)
        self.assertEqual(len(linked),1);self.assertEqual(linked[0]['rows'],[1])
        self.assertEqual(associated_results({'run_path':'unknown'},catalog),[])

if __name__=='__main__':unittest.main()
