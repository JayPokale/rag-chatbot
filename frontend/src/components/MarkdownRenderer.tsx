import { memo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { visit } from "unist-util-visit";
import type { Root, Element, ElementContent } from "hast";
import { CopyButton } from "@/components/CopyButton";

/** Rehype plugin: wrap bare `[1]`-style citation markers in <sup class="citation">
 *  so they read as footnote references. Skips code, where brackets are literal. */
function rehypeCitations() {
  return (tree: Root) => {
    visit(tree, "text", (node, index, parent) => {
      if (!parent || index === undefined) return;
      if (parent.type === "element" && /^(code|pre|a)$/.test(parent.tagName)) return;
      const parts = node.value.split(/(\[\d+\])/);
      if (parts.length < 3) return;
      const out: ElementContent[] = parts
        .filter((p) => p !== "")
        .map((p) => {
          const m = p.match(/^\[(\d+)\]$/);
          if (!m) return { type: "text", value: p };
          const sup: Element = {
            type: "element",
            tagName: "sup",
            properties: { className: ["citation"] },
            children: [{ type: "text", value: p }],
          };
          return sup;
        });
      parent.children.splice(index, 1, ...out);
      return index + out.length; // continue after the inserted nodes
    });
  };
}

/** Plain text of a hast subtree — used to hand the raw code to the copy button. */
function nodeText(node: ElementContent | Element | undefined): string {
  if (!node) return "";
  if (node.type === "text") return node.value;
  if ("children" in node) return node.children.map(nodeText).join("");
  return "";
}

const components: Components = {
  // fenced code -> framed block with a language label + copy button
  pre({ node, children }) {
    const codeEl = node?.children.find(
      (c): c is Element => c.type === "element" && c.tagName === "code",
    );
    const classes = (codeEl?.properties?.className as string[] | undefined) ?? [];
    const lang = classes.find((c) => c.startsWith("language-"))?.slice(9);
    const raw = nodeText(codeEl).replace(/\n$/, "");
    return (
      <div className="code-block my-3 overflow-hidden rounded-xl border bg-muted/50">
        <div className="flex items-center justify-between border-b bg-muted/60 py-1 pl-3 pr-1.5">
          <span className="font-mono text-[11px] text-muted-foreground">{lang ?? "code"}</span>
          <CopyButton text={raw} label="Copy code" />
        </div>
        <pre className="overflow-x-auto p-3 text-[13px] leading-relaxed">{children}</pre>
      </div>
    );
  },
  a({ href, children }) {
    return (
      <a href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  },
  // tables scroll sideways instead of blowing up the layout on mobile
  table({ children }) {
    return (
      <div className="my-3 overflow-x-auto rounded-lg border">
        <table>{children}</table>
      </div>
    );
  },
};

/** Full GFM markdown for answer bodies: headings, lists, tables, blockquotes,
 *  inline/fenced code with syntax highlighting, links. Memoised — final answers
 *  re-render for free while siblings (composer, trail) update around them.
 *  Loaded lazily via Markdown.tsx so the heavy remark/rehype/highlight pipeline
 *  stays out of the initial bundle. */
export default memo(function MarkdownRenderer({ text }: { text: string }) {
  return (
    <div className="prose-chat text-[15px] leading-7 text-card-foreground">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight, rehypeCitations]}
        components={components}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
});
