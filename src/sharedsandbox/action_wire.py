"""Request-local aliases for model decisions; the ledger always sees original IDs."""

FIELDS = {'execution_id': 'id', 'gpu_uuid': 'gpu', 'estimated_memory_mib': 'vram',
          'estimated_host_memory_mib': 'ram', 'capacity': 'cap'}


class ActionWire:
    def __init__(self, observation, mode):
        self.gpus = {f'g{index}': device['uuid'] for index, device in enumerate(observation['devices'])}
        self.pending = {f'p{index}': item['execution_id'] for index, item in enumerate(observation['pending'])}
        self.aliases = {value: key for key, value in {**self.gpus, **self.pending}.items()}
        self.short = mode == 'brief'

    def observation(self, value):
        if isinstance(value, dict):
            return {self.aliases.get(key, key): self.observation(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.observation(item) for item in value]
        return self.aliases.get(value, value) if isinstance(value, str) else value

    def prepare(self, prompt, schema):
        prompt += ' Use only current pending p-index IDs and current device g-index IDs, not historical IDs.'
        if self.short:
            prompt += (' In output only, abbreviate execution_id as id, gpu_uuid as gpu, capacity as cap,'
                       ' estimated_memory_mib as vram and estimated_host_memory_mib as ram (both MiB).'
                       ' Use at most four words for reason. Omit unchanged capacity entries.')
            for group in ('capacities', 'admissions'):
                item = schema['properties'][group]['items']
                item['properties'] = {FIELDS[key]: spec for key, spec in item['properties'].items()}
                item['required'] = [FIELDS[key] for key in item['required']]
        return prompt, schema

    def decode(self, action):
        expanded = dict(action)
        names = {short: full for full, short in FIELDS.items()}
        for group in ('capacities', 'admissions'):
            expanded[group] = []
            for original in action[group]:
                entry = {names[key]: value for key, value in original.items()} if self.short else dict(original)
                entry['gpu_uuid'] = self.gpus[entry['gpu_uuid']]
                if group == 'admissions':
                    entry['execution_id'] = self.pending[entry['execution_id']]
                expanded[group].append(entry)
        return expanded
