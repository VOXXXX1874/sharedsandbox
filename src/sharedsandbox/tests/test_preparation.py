from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from mlebench import cli
from dojo.tasks.mlebench.utils import prepare


class PreparationTests(unittest.TestCase):
    def test_shared_core_and_required_dojo_postprocessing(self):
        self.assertIs(cli.download_and_prepare_dataset, prepare.download_and_prepare_dataset)
        competition_id = 'aerial-cactus-identification'
        with tempfile.TemporaryDirectory() as temporary:
            public = Path(temporary) / competition_id / 'prepared/public'
            public.mkdir(parents=True)
            for split in ('train', 'test'):
                with zipfile.ZipFile(public / f'{split}.zip', 'w') as archive:
                    archive.writestr('sample.jpg', b'image')
            competition = Mock(id=competition_id)
            registry = Mock()
            registry.set_data_dir.return_value.get_competition.return_value = competition
            options = ['-c', competition_id, '--data-dir', temporary]
            with patch.object(cli, 'registry', registry), \
                    patch.object(cli, 'download_and_prepare_dataset') as cli_core, \
                    patch('sys.argv', ['mlebench', 'prepare', *options]):
                cli.main()
            self.assertFalse((public / 'train').exists())
            with patch.object(prepare, 'registry', registry), \
                    patch.object(prepare, 'download_and_prepare_dataset') as dojo_core, \
                    patch('sys.argv', ['prepare', *options]):
                prepare.main()
            self.assertEqual(cli_core.call_args, dojo_core.call_args)
            for split in ('train', 'test'):
                self.assertEqual((public / split / 'sample.jpg').read_bytes(), b'image')
                self.assertFalse((public / f'{split}.zip').exists())
            self.assertTrue((public.parent / 'public.tar').is_file())
