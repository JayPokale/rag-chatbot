import { Scale, ShieldCheck, Truck, Calculator, ReceiptText } from "lucide-react";
import { motion } from "motion/react";

const SAMPLES = [
  { icon: ShieldCheck, text: "What are the conditions for claiming input tax credit under Section 16?" },
  { icon: Truck, text: "Is an e-Way Bill required for goods worth ₹75,000 moved within a state?" },
  { icon: Calculator, text: "Interest on ₹1,00,000 GST paid 30 days late?" },
  { icon: ReceiptText, text: "Under which section can a registered person issue a credit note?" },
];

const container = {
  hidden: {},
  show: { transition: { staggerChildren: 0.07, delayChildren: 0.04 } },
};
const item = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { type: "spring", stiffness: 260, damping: 26 } },
} as const;

export function Home({ onPick }: { onPick: (text: string) => void }) {
  return (
    <motion.div
      variants={container}
      initial="hidden"
      animate="show"
      className="mx-auto flex max-w-2xl flex-col items-center px-4 pt-[9vh] text-center"
    >
      <motion.div
        variants={item}
        className="mb-6 grid size-16 place-items-center rounded-2xl bg-gradient-to-br from-brand to-brand-2 text-brand-fg pop-shadow"
      >
        <Scale className="size-8" />
      </motion.div>
      <motion.h1 variants={item} className="text-3xl font-semibold tracking-tight sm:text-[2.6rem] sm:leading-tight">
        GST <span className="text-gradient font-bold">Assistant</span>
      </motion.h1>
      <motion.p variants={item} className="mt-3 max-w-md text-[15px] leading-relaxed text-muted-foreground">
        Grounded answers on India's GST — Acts, Rules, Notifications and Circulars, cited to
        the primary source. Checks official sources online when the documents fall short.
      </motion.p>

      <motion.div variants={item} className="mt-9 grid w-full gap-2.5 sm:grid-cols-2">
        {SAMPLES.map((s) => (
          <motion.button
            key={s.text}
            onClick={() => onPick(s.text)}
            whileHover={{ y: -2 }}
            whileTap={{ scale: 0.98 }}
            className="group flex items-start gap-3 rounded-xl border bg-card px-4 py-3.5 text-left text-sm text-card-foreground transition-colors hover:border-ring/50 hover:card-shadow"
          >
            <s.icon className="mt-0.5 size-4 shrink-0 text-brand/70 transition-colors group-hover:text-brand" />
            <span className="line-clamp-2 text-muted-foreground transition-colors group-hover:text-foreground">
              {s.text}
            </span>
          </motion.button>
        ))}
      </motion.div>
    </motion.div>
  );
}
