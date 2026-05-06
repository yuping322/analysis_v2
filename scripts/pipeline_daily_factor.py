"""Daily factor computation wrapper. Called by cron every trading day."""
import subprocess, sys, argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', required=True)
    parser.add_argument('--cache-dir', default='data_cache')
    args = parser.parse_args()

    subprocess.run([
        sys.executable, 'run_all.py',
        '--date', args.date,
        '--cache-dir', args.cache_dir,
    ], check=True)
    print(f"Factor computation complete for {args.date}")

if __name__ == '__main__':
    main()
