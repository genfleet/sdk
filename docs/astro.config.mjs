import fs from 'node:fs';
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

const pyproject = fs.readFileSync(new URL('../pyproject.toml', import.meta.url), 'utf8');
const versionMatch = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
if (!versionMatch) {
  throw new Error('Could not read version from ../pyproject.toml');
}
const sdkVersion = versionMatch[1];

export default defineConfig({
  site: 'https://docs.genfleet.ai',
  base: '/sdk',
  outDir: './dist/sdk',
  integrations: [
    starlight({
      title: 'Genfleet SDK',
      description: `Developer documentation for genfleet-sdk v${sdkVersion} — build, serve, and publish AI agents on Genfleet.`,
      logo: {
        light: './images/logo.svg',
        dark: './images/logo_white.svg',
        alt: 'Genfleet',
      },
      favicon: '/images/favicon/favicon.ico',
      head: [
        {
          tag: 'link',
          attrs: { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/sdk/images/favicon/favicon-32x32.png' },
        },
        {
          tag: 'link',
          attrs: { rel: 'icon', type: 'image/png', sizes: '16x16', href: '/sdk/images/favicon/favicon-16x16.png' },
        },
        {
          tag: 'link',
          attrs: { rel: 'apple-touch-icon', sizes: '180x180', href: '/sdk/images/favicon/apple-touch-icon.png' },
        },
      ],
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/genfleet/sdk' },
      ],
      components: {
        SiteTitle: './src/components/SiteTitle.astro',
      },
      customCss: ['./src/styles/brand.css'],
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            { label: 'Overview & Quickstart', slug: 'index' },
            { label: 'Agent Skill', slug: 'skill' },
            { label: 'Publish on Genfleet', slug: 'publish' },
          ],
        },
        {
          label: 'Guides',
          items: [
            { label: 'agent.toml reference', slug: 'guides/manifest' },
            { label: 'The agent factory', slug: 'guides/agent-factory' },
            { label: 'Writing a connector', slug: 'guides/connectors' },
            { label: 'Approvals & outbound messages', slug: 'guides/approvals-and-messaging' },
            { label: 'Agent views', slug: 'guides/views' },
            { label: 'Scheduled & event-driven work', slug: 'guides/triggers' },
            { label: 'Workflow state', slug: 'guides/state' },
            { label: 'Files & media parts', slug: 'guides/media' },
            { label: 'Runtime skills', slug: 'guides/skills' },
            { label: 'Company knowledge & sheets', slug: 'guides/knowledge-and-sheets' },
          ],
        },
        {
          label: 'Reference',
          items: [
            { label: 'API Reference', slug: 'reference/api' },
            { label: 'A2A Server (serve)', slug: 'reference/serve' },
            { label: 'Examples & Frameworks', slug: 'reference/examples' },
            { label: 'All Exports', slug: 'reference/exports' },
          ],
        },
      ],
    }),
  ],
});
