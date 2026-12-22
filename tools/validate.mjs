import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { strict as assert } from 'node:assert'
import validator from 'gltf-validator'

const root = process.argv[2] || 'refbake/studio/samples'
const names = Object.keys(
  JSON.parse(await readFile(join(root, 'index.json'), 'utf8')),
)
for (const name of names) {
  const path = join(root, name)
  const report = JSON.parse(await readFile(join(path, 'report.json'), 'utf8'))
  for (const item of ['input', 'coverage', 'naive', 'refined']) {
    const uri = join(path, item + '.glb')
    const buf = await readFile(uri)
    assert.equal(buf.length, report.bytes[item])
    const result = await validator.validateBytes(buf, {
      uri,
      format: 'glb',
      writeTimestamp: false,
      maxIssues: 0,
    })
    const { numErrors, numWarnings } = result.issues
    console.log(uri, numErrors, numWarnings)
    assert.equal(numErrors + numWarnings, 0, JSON.stringify(result.issues))
    assert.equal(result.info.totalTriangleCount, report.triangles)
  }
}
