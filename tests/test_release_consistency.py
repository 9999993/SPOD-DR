"""Check source-tree model/policy mappings and exact manifest overlap.


"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import unittest
import sys
import zipfile
import xml.etree.ElementTree as ET
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/scripts'))
from native_settings import native_settings

ROOT = Path(__file__).resolve().parents[1]
ROLES = ('TRAIN', 'DEV', 'CAL', 'DDR', 'IDRiD', 'MESSIDOR-2')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def registered_file(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'Missing or invalid registered file: {relative}')
    return path


class ReleaseConsistencyTests(unittest.TestCase):
    def test_full_swin_calibration_fields_match_main_results(self):
        main = {(r['backbone'], r['cohort']): r for r in rows(ROOT / 'results/main.csv')}
        full = [r for r in rows(ROOT / 'results/ablation.csv')
                if r['backbone'] == 'SwinTiny' and r['variant'] == 'FULL']
        self.assertEqual(len(full), 3)
        for row in full:
            for field in ('nll', 'brier', 'ece'):
                self.assertTrue(row[field])
                self.assertEqual(row[field], main[(row['backbone'], row['cohort'])][field])

    def test_ablation_workbook_has_cached_change_values(self):
        ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
              'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
              'p': 'http://schemas.openxmlformats.org/package/2006/relationships'}
        with zipfile.ZipFile(ROOT / 'docs/assets/spod-dr/manuscript-tables.xlsx') as book:
            workbook = ET.fromstring(book.read('xl/workbook.xml'))
            sheet = next(s for s in workbook.findall('m:sheets/m:sheet', ns)
                         if s.attrib['name'] == 'Ablation_changes')
            relationship = sheet.attrib[f'{{{ns["r"]}}}id']
            rels = ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
            target = next(r.attrib['Target'] for r in rels.findall('p:Relationship', ns)
                          if r.attrib['Id'] == relationship).lstrip('/')
            worksheet = ET.fromstring(book.read(target if target.startswith('xl/') else 'xl/' + target))
            cells = {c.attrib['r']: c for c in worksheet.findall('.//m:c', ns)}
            for number in range(2, 47):
                for column in ('D', 'E'):
                    with self.subTest(cell=f'{column}{number}'):
                        cell = cells[f'{column}{number}']
                        self.assertIsNotNone(cell.find('m:f', ns))
                        self.assertTrue(cell.find('m:v', ns).text)

    def test_model_index_and_policies(self):
        models = rows(ROOT / 'checkpoints/models.csv')
        self.assertEqual(Counter(r['family'] for r in models),
                         {'main': 5, 'native': 5, 'ablation': 30, 'sensitivity': 40})
        for field in ('artifact_id', 'weight_file', 'policy_file'):
            self.assertEqual(len({r[field] for r in models}), len(models), field)
        for row in models:
            with self.subTest(artifact=row['artifact_id']):
                if row['family'] == 'native':
                    config = native_settings(row['backbone'])
                elif row['family'] == 'ablation' and not row['config_file']:
                    settings = [r for r in rows(ROOT / 'results/readout_settings.csv') if r['id'] == row['artifact_id'].split('/', 1)[1]]
                    self.assertEqual(len(settings), 1)
                    self.assertEqual(settings[0]['variant'], row['variant'])
                    config = settings[0]
                else:
                    config = json.loads(registered_file(row['config_file']).read_text(encoding='utf-8'))
                if row['family'] == 'native': self.assertEqual(row['config_file'], '')
                policy_bytes = (json.loads((ROOT / 'checkpoints/readout_policies.json').read_text(encoding='utf-8'))[row['artifact_id']].encode('utf-8') if row['family'] == 'ablation' and not row['config_file'] else registered_file(row['policy_file']).read_bytes())
                policy = json.loads(policy_bytes)
                self.assertEqual(config['backbone'], row['backbone'])
                self.assertEqual(hashlib.sha256(policy_bytes).hexdigest(), row['policy_sha256'])
                self.assertEqual(policy['backbone'], row['backbone'])
                self.assertEqual(policy['model_sha256'], row['weight_sha256'])
                self.assertEqual(policy['selection']['status'], 'PASS')

    def test_each_model_has_the_expected_split_mapping(self):
        models = rows(ROOT / 'checkpoints/models.csv')
        splits = rows(ROOT / 'data/manifests/model_splits.csv')
        self.assertEqual(len(splits), len(models))
        self.assertEqual({r['artifact_id'] for r in models}, {r['artifact_id'] for r in splits})
        self.assertEqual(len({r['artifact_id'] for r in splits}), len(splits))
        for row in splits:
            for role in (*ROLES, 'DEV_FOLDS'):
                with self.subTest(artifact=row['artifact_id'], role=role):
                    self.assertEqual(row[role], f'common/{role}.csv')
                    registered_file(f'data/manifests/{row[role]}')

    def test_no_exact_source_image_id_overlap(self):
        owners = {}
        for role in ROLES:
            seen = set()
            for row in rows(ROOT / 'data/manifests/common' / f'{role}.csv'):
                key = (row['source'], row['image_id'])
                self.assertTrue(all(key), role)
                self.assertNotIn(key, seen, f'duplicate image ID within {role}')
                self.assertNotIn(key, owners, f'image ID occurs in both {owners.get(key)} and {role}')
                seen.add(key)
                owners[key] = role


if __name__ == '__main__':
    unittest.main()
