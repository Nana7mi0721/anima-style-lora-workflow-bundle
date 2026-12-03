/**
 * 测试替身：本地跑冒烟时不经过 DSH。
 *
 * 这里对齐 DSH 0.2.3 的 `defineTool` 契约（output 必填），而不是恒等返回：
 * 否则离线测试会放过一个到宿主才炸的缺 output 定义。
 * （真正运行时由 harness 提供 @deepseek-ai/dsh-tools。）
 */
export function defineTool(definition) {
  if (!definition || typeof definition.name !== 'string' || definition.name.length === 0) {
    throw new TypeError('defineTool: name is required')
  }
  if (typeof definition.description !== 'string' || definition.description.length === 0) {
    throw new TypeError(`defineTool(${definition.name}): description is required`)
  }
  if (!definition.parameters || typeof definition.parameters !== 'object') {
    throw new TypeError(`defineTool(${definition.name}): parameters is required`)
  }
  const output = definition.output
  if (!output || typeof output !== 'object' || !output.schema || typeof output.render !== 'function') {
    throw new TypeError(`defineTool(${definition.name}): output { schema, render } is required`)
  }
  if (typeof definition.execute !== 'function') {
    throw new TypeError(`defineTool(${definition.name}): execute is required`)
  }
  return definition
}

export default { defineTool }
